"""Strict Gmsh 2.2 ASCII reader and reproducible channel test meshes."""
from pathlib import Path
import shlex
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from matplotlib.path import Path as Polygon
from physgraph.core.types import Mesh2D
from physgraph.fem.boundary import exterior_edges
from physgraph.mesh.quality import mesh_quality
from .case import identity


def generate(case, layout, path):
    from time import perf_counter
    tick = perf_counter()
    cfg = case.spec['layouts'][layout]
    h = cfg['h']
    rng = np.random.default_rng(cfg['seed'])
    body = case.polygon()
    direction = body-case.center
    direction /= np.linalg.norm(direction,axis=1)[:,None]
    ring = body+cfg['first_layer']*direction
    x,y = np.meshgrid(np.arange(h*.65,case.length-h*.4,h),np.arange(h*.65,case.height-h*.4,h))
    grid = np.column_stack((x.ravel(),y.ravel()))
    grid += rng.uniform(-.19*h,.19*h,grid.shape)
    if 'wake_spacing' in cfg:
        spacing = cfg['wake_spacing']
        lo, hi = np.array([.28, .10]), np.array([.98, .30])
        grid = grid[~np.all((lo <= grid) & (grid < hi), axis=1)]
        wx, wy = np.meshgrid(*(np.arange(a + spacing/2, b - spacing/4, spacing)
                               for a, b in zip(lo, hi, strict=True)))
        extra = np.column_stack((wx.ravel(), wy.ravel()))
        grid = np.vstack((grid, extra + rng.uniform(-.16*spacing, .16*spacing, extra.shape)))
    grid = grid[~Polygon(body+(cfg['first_layer']+.45*h)*direction).contains_points(grid)]
    x,y = np.linspace(0,case.length,34),np.linspace(0,case.height,9)
    outer = np.vstack((np.column_stack((x,0*x)),np.column_stack((x,0*x+case.height)),
                       np.column_stack((0*y,y)),np.column_stack((0*y+case.length,y))))
    points = np.unique(np.vstack((outer,body,ring,grid)),axis=0)
    cells = Delaunay(points).simplices
    cells = cells[~Polygon(body).contains_points(points[cells].mean(axis=1))]
    edges = cells[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    _,idx,count = np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    edges = edges[idx[count==1]]
    roles = case.spec['roles']
    names = list(roles)
    with Path(path).open('x') as f:
        f.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n5\n')
        for i,name in enumerate(names,1):
            f.write(f'1 {i} "{name}"\n')
        f.write(f'2 5 "fluid"\n$EndPhysicalNames\n$Nodes\n{len(points)}\n')
        for i,(u,v) in enumerate(points,1):
            f.write(f'{i} {u:.17g} {v:.17g} 0\n')
        f.write(f'$EndNodes\n$Elements\n{len(edges)+len(cells)}\n')
        for i,(a,b) in enumerate(edges,1):
            xy = points[[a,b]]
            if np.all(xy[:,0]==0): role='inlet'
            elif np.all(xy[:,0]==case.length): role='outlet'
            elif np.all(xy[:,1]==0) or np.all(xy[:,1]==case.height): role='wall'
            else: role='obstacle'
            group = next(j for j,name in enumerate(names,1) if roles[name]==role)
            f.write(f'{i} 1 2 {group} {group} {a+1} {b+1}\n')
        for i,(a,b,c) in enumerate(cells,len(edges)+1):
            f.write(f'{i} 2 2 5 5 {a+1} {b+1} {c+1}\n')
        f.write('$EndElements\n')
    return perf_counter()-tick


def read_mesh(case,path):
    lines = Path(path).read_text().splitlines()
    def section(name):
        a=lines.index('$'+name)+1
        return lines[a:lines.index('$End'+name,a)]
    def counted(name):
        count,*rows=section(name)
        if int(count)!=len(rows):
            raise ValueError('incorrect Gmsh section length for '+name)
        return rows
    if section('MeshFormat')!=['2.2 0 8']:
        raise ValueError('require Gmsh 2.2 ASCII planar linear triangles')
    names={}
    for row in counted('PhysicalNames'):
        dim,key,name=shlex.split(row)
        names[int(dim),int(key)]=name
    nodes,lookup=[],{}
    for row in counted('Nodes'):
        key,x,y,z=row.split()
        if int(key) in lookup or float(z)!=0:
            raise ValueError('duplicate node or nonplanar coordinate')
        lookup[int(key)]=len(nodes)
        nodes.append([float(x),float(y)])
    cells,edges,tags=[],[],[]
    seen=set()
    for row in counted('Elements'):
        eid,kind,n,*data=map(int,row.split())
        if eid in seen or n<1 or kind not in (1,2) or len(data)!=n+kind+1:
            raise ValueError('invalid or unsupported Gmsh element')
        seen.add(eid)
        try:
            name=names[kind,data[0]]
            ids=[lookup[k] for k in data[n:]]
        except KeyError as error:
            raise ValueError('undefined physical group or node') from error
        if kind==2:
            if name!='fluid': raise ValueError('require a single fluid domain')
            cells.append(ids)
        else:
            if name not in case.spec['roles']:
                raise ValueError('unmapped physical boundary name')
            role=case.spec['roles'][name]
            tags.append('right' if role=='outlet' else role)
            edges.append(ids)
    xy,t,e=np.asarray(nodes),np.asarray(cells),np.asarray(edges)
    mask=np.zeros(len(xy),bool)
    mask[e]=True
    mesh=Mesh2D(xy,t,mask,e,np.asarray(tags))
    quality=mesh_quality(mesh)
    ext=exterior_edges(mesh)
    if (quality['holes']!=1 or quality['min_scaled_quality']<1e-4 or
            set(map(tuple,ext))!=set(map(tuple,e))):
        raise ValueError('require one hole, quality >= 1e-4 and fluid-left oriented boundary lines')
    if len(np.unique(xy,axis=0))!=len(xy):
        raise ValueError('coincident vertices')
    poly=case.polygon()
    body_edges=e[mesh.boundary_edge_tags=='obstacle']
    dist,ids=cKDTree(poly).query(xy[body_edges])
    expected={(i,(i-1)%len(poly)) for i in range(len(poly))}
    actual=set(map(tuple,ids))
    if (set(tags)!={'inlet','wall','right','obstacle'} or
            np.any(xy<0) or np.any(xy>[case.length,case.height]) or
            not np.isclose(max(quality['boundary_signed_areas']),case.length*case.height,rtol=0,atol=1e-12)):
        raise ValueError('incomplete rectangular channel or boundary roles')
    if len(body_edges)!=len(poly) or dist.max()>1e-12 or expected!=actual:
        raise ValueError('obstacle facets differ from declared clockwise polygon')
    for (a,b),tag in zip(xy[e],tags,strict=True):
        match={'right':a[0]==b[0]==case.length,'inlet':a[0]==b[0]==0.,
               'wall':a[1]==b[1] and a[1] in (0.,case.height),'obstacle':True}
        if not match[tag]:
            raise ValueError('boundary role incompatible with channel position')
    polygon_id=identity(sorted((tag,*a,*b) for (a,b),tag in zip(xy[e],tags,strict=True)))
    return mesh,quality,polygon_id
