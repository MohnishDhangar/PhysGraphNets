"""Native P2/P1 topology stored once. Directed arcs carry physical normals."""
import numpy as np
from physgraph.experiments.stage3b.geometry import signed_areas
from physgraph.fem.boundary import exterior_edges
from .records import require


def topology(d):
    m,s = d.mesh,d.space
    t,v = m.triangles,m.nodes
    area = signed_areas(m)
    pairs = t[:,[[0,1],[1,2],[2,0]]]
    edges,inv = np.unique(np.sort(pairs.reshape(-1,2),axis=1),axis=0,return_inverse=True)
    ids = np.arange(len(edges))
    arcs = np.vstack((edges,edges[:,::-1]))
    mapping = np.tile(ids,2)
    lengths = np.linalg.norm(v[edges[:,1]]-v[edges[:,0]],axis=1)
    tags = np.full(len(edges),'interior',dtype='U32')
    normals = np.zeros((len(edges),2))
    index = {tuple(e):i for i,e in enumerate(edges)}
    require(set(map(tuple,exterior_edges(m)))==set(map(tuple,m.boundary_edges)), 'orientation')
    for (i,j),tag in zip(m.boundary_edges,m.boundary_edge_tags,strict=True):
        k = index[tuple(sorted((i,j)))]
        x,y = v[j]-v[i]
        normals[k] = [y,-x]/lengths[k]
        tags[k] = tag
    require(np.linalg.norm(lengths@normals)<1e-12,'open normal integral')
    require(np.array_equal(s.cells,np.column_stack((t,len(v)+inv.reshape(-1,3)))) and
            np.array_equal(s.points,np.vstack((v,v[edges].mean(axis=1)))), 'local P2 map')
    return dict(vertices=v,triangles=t,edges=edges,arcs=arcs,arc_to_edge=mapping,
                normals=normals,tags=tags,lengths=lengths,boundary=m.boundary_edges,
                velocity_points=s.points,velocity_cells=s.cells,areas=area,
                vertex_area=np.bincount(t.ravel(),weights=np.repeat(area/3,3)),
                scales=np.array(d.case.scales),dt=d.case.dt,output_dt=d.case.cadence)


def pack(graph,u,p):
    require(u.shape==graph['velocity_points'].shape and p.shape==(len(graph['vertices']),)
            and u.dtype==p.dtype==np.float64 and np.isfinite(u).all() and np.isfinite(p).all(),
            'require finite native mixed fields')
    return np.concatenate((u.ravel(),p))


def unpack(graph,x):
    n = 2*len(graph['velocity_points'])
    require(x.shape==(n+len(graph['vertices']),) and x.dtype==np.float64 and np.isfinite(x).all(),
            'invalid mixed coefficients')
    return x[:n].reshape(-1,2),x[n:]
