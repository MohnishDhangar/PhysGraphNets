"""Local fixed-chord h/2 perturbations of the two admitted H1 layouts."""
from pathlib import Path
from time import perf_counter

import numpy as np

from physgraph.core.types import Mesh2D
from physgraph.experiments.stage3b.geometry import signed_areas
from physgraph.fem.flow_transfer import field_interpolator
from physgraph.teacher.trajectory import Domain
from physgraph.teacher.traction_audit import polynomials
from .meshes import HalfSegments, describe, write_mesh
from .mixed import topology
from .records import DT, digest, publish, require
from .trajectory import resolve as parent_domain


class QuarterSegments(HalfSegments):
    """The same 32 chords, each split twice. No analytical re-sampling."""
    def polygon(self):
        v = super().polygon()
        return np.stack((v,(v+np.roll(v,-1,axis=0))/2),axis=1).reshape(-1,2)


def region(mesh, arm):
    x,y = mesh.nodes[mesh.triangles].mean(axis=1).T
    if arm=='W':
        return (x>.35)&(x<1.)&(y>.1)&(y<.3)
    if arm=='B':
        return (x-.2)**2+(y-.2)**2 < .11**2
    raise ValueError('unknown intervention')


def children(nodes, tri, mid):
    """Split exactly the sides carrying a shared midpoint. Keep CCW order."""
    flags = mid>=0
    n = int(flags.sum())
    if n == 0:
        return [tuple(tri)]
    if n == 3:
        a,b,c = tri
        i,j,k = mid
        return [(a,i,k),(i,b,j),(k,j,c),(i,j,k)]
    # With two marked edges, rotate the unmarked side to 20.
    rot = flags.argmax() if n == 1 else (flags.argmin()+1)%3
    a,b,c = np.roll(tri,-rot)
    i,j,_ = np.roll(mid,-rot)
    if n == 1:
        return [(a,i,c),(i,b,c)]
    # Choose the shorter diagonal of the remaining trapezoid. In a tie,
    # use the physical endpoint order, independent of vertex numbering.
    def cost(x,y):
        return (np.sum((nodes[x]-nodes[y])**2),*nodes[x],*nodes[y])
    if cost(a,j) <= cost(c,i):
        return [(i,b,j),(a,i,j),(a,j,c)]
    return [(i,b,j),(a,i,c),(i,j,c)]


def closure(parent, marked):
    """Promote only poor transition cells. The protected boundaries remain a hard gate."""
    nv = len(parent.mesh.nodes)
    edges = parent.space.cells[:,3:]-nv
    promoted = np.zeros(len(marked),dtype=bool)
    while True:
        chosen = np.unique(edges[marked|promoted])
        active = np.isin(edges,chosen)
        partial = np.flatnonzero(active.any(axis=1)&~active.all(axis=1))
        if not len(partial):
            break
        templates,owner = [],[]
        for k in partial:
            sub = children(parent.space.points,parent.mesh.triangles[k],
                           np.where(active[k],edges[k]+nv,-1))
            templates.extend(sub)
            owner.extend([k]*len(sub))
        xy = parent.space.points[np.asarray(templates)]
        sizes = np.sort(np.linalg.norm(xy-np.roll(xy,-1,axis=1),axis=2),axis=1)
        a,b,c = sizes.T
        theta = np.degrees(np.arccos(np.clip((b*b+c*c-a*a)/(2*b*c),-1,1)))
        poor = (theta<3)|(c/a>12)
        if not poor.any():
            break
        promoted[np.asarray(owner)[poor]] = True
    return chosen,promoted


def split(parent, marked):
    mesh = parent.mesh
    graph = topology(parent)
    old = len(mesh.nodes)
    indices = parent.space.cells[:,3:]-old
    require(marked.shape==(len(indices),) and marked.dtype==bool and np.any(marked),
            'empty or invalid target')
    selected,promoted = closure(parent,marked)
    mid = np.full(len(graph['edges']),-1,dtype=np.int64)
    mid[selected] = old+np.arange(len(selected))
    nodes = np.vstack((mesh.nodes,parent.space.points[old+selected]))
    mids = mid[indices]
    triangles,owner = [],[]
    for k,(cell,m) in enumerate(zip(mesh.triangles,mids,strict=True)):
        sub = children(nodes,cell,m)
        triangles.extend(sub)
        owner.extend([k]*len(sub))
    lookup = {tuple(e):i for e,i in zip(graph['edges'],mid,strict=True)}
    boundary,tags = [],[]
    for (a,b),tag in zip(mesh.boundary_edges,mesh.boundary_edge_tags,strict=True):
        i = lookup[tuple(sorted((a,b)))]
        parts = [(a,b)] if i<0 else [(a,i),(i,b)]
        boundary.extend(parts)
        tags.extend([tag]*len(parts))
    marker = np.zeros(len(nodes),dtype=bool)
    marker[np.asarray(boundary)] = True
    child = Mesh2D(nodes,np.array(triangles),marker,np.array(boundary),np.array(tags))
    return child,dict(parent_cell=np.asarray(owner),midpoint=mid,marked=marked,promoted=promoted,
                      split_count=(mids>=0).sum(axis=1))


def check(parent,child,witness,arm):
    """Independently check partition, shared edges and unmodified exterior."""
    m,h = parent.mesh,child.mesh
    g,c = topology(parent),topology(child)
    mid = witness['midpoint']
    owner = witness['parent_cell']
    marked = region(m,arm)
    require(np.array_equal(witness['marked'],marked),'wrong region')
    require(np.array_equal(h.nodes[:len(m.nodes)],m.nodes),'vertex moved')
    expected,added = closure(parent,marked)
    require(np.array_equal(added,witness['promoted']),'transition closure')
    require(np.array_equal(np.flatnonzero(mid>=0),expected),
            'wrong marked edges')
    children_edges = set(map(tuple,c['edges']))
    for (a,b),i in zip(g['edges'],mid,strict=True):
        if i<0:
            require((a,b) in children_edges,'unmarked side missing')
        else:
            require((a,b) not in children_edges and (a,i) in children_edges and (b,i) in children_edges
                    and np.array_equal(h.nodes[i],(m.nodes[a]+m.nodes[b])/2),'nonconforming split')
    areas = signed_areas(h)
    delta = np.bincount(owner,weights=areas,minlength=len(m.triangles))-signed_areas(m)
    require(areas.min()>0 and np.max(abs(delta))<1e-15,'parent area coverage')
    allowed = np.column_stack((m.triangles,mid[parent.space.cells[:,3:]-len(m.nodes)]))[owner]
    require((h.triangles[:,:,None]==allowed[:,None,:]).any(axis=2).all(),'child outside owner')
    counts = witness['split_count']
    require(np.array_equal(np.bincount(owner),1+counts) and np.all(counts[marked]==3),'partition count')
    protected = np.zeros(len(m.nodes),dtype=bool)
    boundary = m.boundary_edges if arm=='W' else m.boundary_edges[m.boundary_edge_tags!='obstacle']
    protected[boundary]=True
    require(np.all(counts[protected[m.triangles].any(axis=1)]==0),'protected boundary cell changed')
    for tag,row in parent.quality['boundary_by_tag'].items():
        other = child.quality['boundary_by_tag'][tag]
        multiple = 2 if arm=='B' and tag=='obstacle' else 1
        require(abs(row['length']-other['length'])<1e-12 and other['edges']==row['edges']*multiple,
                'boundary inheritance')
    require(child.quality['min_angle_degrees']>=3 and child.quality['max_cell_edge_ratio']<=12,
            'poor transition quality')
    err = {}
    for degree,points in [(1,h.nodes),(2,child.space.points)]:
        source = m.nodes if degree==1 else parent.space.points
        n = 3 if degree==1 else 6
        op = field_interpolator(parent.space,points,degree)
        err[str(degree)] = float(abs(op@polynomials(source)[:,:n]-polynomials(points)[:,:n]).max())
        require(err[str(degree)]<1e-12,'polynomial transfer')
    changed = m.nodes[m.triangles[counts>0]].reshape(-1,2)
    return dict(selected=int(marked.sum()),promoted=int(added.sum()),transition=int(((counts>0)&~marked).sum()),
                histogram=np.bincount(counts,minlength=4).tolist(),parent_area_max=float(abs(delta).max()),
                monomial_max=err,changed_extents_m=[changed.min(axis=0).tolist(),changed.max(axis=0).tolist()])


def prepare(work, spec, out, arm):
    result = {}
    for parent_id in ('F32-H1','R32-H1'):
        job = parent_id+'-'+arm
        folder = work/job
        folder.mkdir(exist_ok=True,parents=True)
        parent = parent_domain(parent_id,work/parent_id/'mesh.msh',spec)
        tick = perf_counter()
        mesh,witness = split(parent,region(parent.mesh,arm))
        path = folder/'mesh.msh'
        write_mesh(mesh,parent.case,path)
        generated = perf_counter()-tick
        np.savez_compressed(folder/'inheritance.npz',**witness)
        case = (HalfSegments if arm=='W' else QuarterSegments)(spec,dt=DT)
        child = Domain(case,path)
        proof = check(parent,child,witness,arm)
        info = describe(child,folder)
        x,y = parent.space.points.T
        u = np.column_stack((x*x+x*y,y*y-x*y))
        metrics = parent.diag.evaluate(u,parent.mesh.nodes@[2.,-3.],0.)
        change = max(abs(metrics[k]-v) for k,v in zip(('drag','lift','moment'),info['manufactured_loads'],strict=True))
        require(change<1e-11,'load changed')
        result[job]=dict(**info,**proof,generation_s=generated,load_change_max=change,
                         parent_sha256=digest(parent.path),map_sha256=digest(folder/'inheritance.npz'))
        print(job,proof,info['nodes'],info['triangles'],info['dofs'],info['min_angle_degrees'],
              info['mesh_sha256'],flush=True)
        del parent,child
    publish(out/('mesh-'+arm+'.json'),result)


CONTROL_MESHES = {
    'F32-H1-W':'3c849afe775215c67a43fa378e02e60986450c0ea81acc4593c01816bcf7ca0e',
    'R32-H1-W':'f4604803ef98b71f41c1181262531892fe780bed9fdbdcca3fd3e70be6295b8d',
}


def resolve(job, path, spec):
    from .records import PHYSICS
    if job not in CONTROL_MESHES:
        return parent_domain(job,path,spec)
    require(digest(path)==CONTROL_MESHES[job],'selected control and mesh conflict')
    case = (HalfSegments if job.endswith('-W') else QuarterSegments)(spec,dt=DT)
    require(case.physical_id==PHYSICS and case.arm=='N1' and case.cadence==.04 and
            case.duration==8 and case.spec['geometry']['facets']==32,'invalid control case')
    return Domain(case,path)
