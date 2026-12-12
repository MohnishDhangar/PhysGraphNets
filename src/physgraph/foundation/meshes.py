"""One affine red split of the frozen ellipse layouts."""
from time import perf_counter
import numpy as np

from physgraph.experiments.stage3b.geometry import refine, signed_areas
from physgraph.fem.flow_transfer import field_interpolator
from physgraph.teacher.case import Channel
from physgraph.teacher.trajectory import Domain
from physgraph.teacher.traction_audit import TractionAudit, polynomials
from .mixed import topology
from .records import DT, PARENTS, PHYSICS, digest, publish, require


class HalfSegments(Channel):
    def polygon(self):
        p = super().polygon()
        return np.stack((p,(p+np.roll(p,-1,axis=0))/2),axis=1).reshape(-1,2)


def write_mesh(mesh,case,path):
    roles = case.spec['roles']
    group = {role:i for i,role in enumerate(roles.values(),1)}
    group['right'] = group['outlet']
    with path.open('x') as f:
        f.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n5\n')
        for j,name in enumerate(roles,1):
            f.write(f'1 {j} "{name}"\n')
        f.write(f'2 5 "fluid"\n$EndPhysicalNames\n$Nodes\n{len(mesh.nodes)}\n')
        for j,(x,y) in enumerate(mesh.nodes,1):
            f.write(f'{j} {x:.17g} {y:.17g} 0\n')
        n = len(mesh.boundary_edges)
        f.write(f'$EndNodes\n$Elements\n{n+len(mesh.triangles)}\n')
        for j,((a,b),tag) in enumerate(zip(mesh.boundary_edges,mesh.boundary_edge_tags,strict=True),1):
            k = group[tag]
            f.write(f'{j} 1 2 {k} {k} {a+1} {b+1}\n')
        for j,(a,b,c) in enumerate(mesh.triangles,n+1):
            f.write(f'{j} 2 2 5 5 {a+1} {b+1} {c+1}\n')
        f.write('$EndElements\n')


def check_pair(parent,child):
    p,h = parent.mesh,child.mesh
    require(np.array_equal(h.nodes,parent.space.points),'child vertices differ from parent P2 sites')
    require(np.max(abs(signed_areas(h).reshape(-1,4)-signed_areas(p)[:,None]/4))<1e-15,'cell area')
    a,b = p.boundary_edges.T
    sub = h.boundary_edges.reshape(-1,2,2)
    require(np.array_equal(sub[:,0,0],a) and np.array_equal(sub[:,1,1],b)
            and np.array_equal(sub[:,0,1],sub[:,1,0])
            and np.array_equal(h.nodes[sub[:,0,1]],p.nodes[p.boundary_edges].mean(axis=1))
            and np.array_equal(h.boundary_edge_tags,np.repeat(p.boundary_edge_tags,2)),
            'segment midpoint, orientation or tag')
    for tag,v in parent.quality['boundary_by_tag'].items():
        require(abs(v['length']-child.quality['boundary_by_tag'][tag]['length'])<1e-12,'length')
    for degree,points in [(1,h.nodes),(2,child.space.points)]:
        src = p.nodes if degree==1 else parent.space.points
        basis = field_interpolator(parent.space,points,degree)
        n = 3 if degree==1 else 6
        err = abs(basis@polynomials(src)[:,:n]-polynomials(points)[:,:n]).max()
        require(err<1e-12,'polynomial transfer')
    return sub.tolist()


def describe(d,folder):
    g = topology(d)
    path = folder/'graph.npz'
    np.savez_compressed(path,**g)
    with np.load(path) as saved:
        require(all(np.array_equal(v,saved[k]) for k,v in g.items()),'graph mismatch')
    x,y = d.space.points.T
    u = np.column_stack((x*x+x*y,y*y-x*y))
    p = d.mesh.nodes@[2.,-3.]
    ref = TractionAudit(d.space,d.case).evaluate(u,p)
    independent = (ref['pressure_force']+ref['viscous_force']).sum(axis=0)
    diag = d.diag.evaluate(u,p,0.)
    loads = [diag[k] for k in ('drag','lift','moment')]
    err = max(abs(np.r_[independent,ref['moment']]-loads))
    require(err<1e-11,'manufactured load')
    return dict(**d.quality,mesh_sha256=digest(d.path),keys=d.keys,edges=len(g['edges']),
                p2=len(x),graph_bytes=path.stat().st_size,graph_sha256=digest(path),
                manufactured_loads=loads,independent_error=err,
                field_bytes=8*d.quality['dofs'],obstacle_area=-d.quality['boundary_signed_areas'][0])


def prepare(root,out):
    result = {}
    for layout,sha in PARENTS.items():
        folder = root/'native'/(layout+'-1p25ms')
        spec = folder/'case.json'
        require(digest(folder/'mesh.msh')==sha,'wrong parent')
        parent = Domain(Channel(spec,dt=DT),folder/'mesh.msh')
        require(parent.keys['physical']==PHYSICS, 'unexpected case')
        child = layout+'-H1'
        for name in (layout,child):
            (root/name).mkdir(parents=True,exist_ok=True)
        result[layout] = describe(parent,root/layout)
        tick = perf_counter()
        dest = root/child/'mesh.msh'
        if not dest.exists():
            write_mesh(refine(parent.mesh),parent.case,dest)
        generation_s = perf_counter()-tick
        fine = Domain(HalfSegments(spec,dt=DT),dest)
        segments = check_pair(parent,fine)
        result[child] = dict(**describe(fine,root/child),generation_s=generation_s,
                             parent=sha,boundary_children=segments)
        require(np.max(abs(np.subtract(result[layout]['manufactured_loads'],
                                       result[child]['manufactured_loads'])))<1e-11,'load change')
        print(child,result[child]['mesh_sha256'],flush=True)
    publish(out/'mesh_manifest.json',result)
