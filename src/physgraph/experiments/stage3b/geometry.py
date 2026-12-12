"""Controlled geometry transformations for CPU qualification."""
from dataclasses import replace

import numpy as np

from physgraph.core.types import Mesh2D


def refine(mesh):
    """Uniformly split affine triangles without moving the boundary polygon."""
    t=mesh.triangles
    pairs=np.sort(t[:,[[0,1],[1,2],[2,0]]],axis=2)
    edges,ids=np.unique(pairs.reshape(-1,2),axis=0,return_inverse=True)
    midpoint=ids.reshape(-1,3)+len(mesh.nodes)
    a,b,c=t.T
    ab,bc,ca=midpoint.T
    triangles=np.column_stack((a,ab,ca,ab,b,bc,ca,bc,c,ab,bc,ca)).reshape(-1,3)
    lookup={tuple(edge):len(mesh.nodes)+i for i,edge in enumerate(edges)}
    boundary_edges=[]
    for x,y in mesh.boundary_edges:
        mid=lookup[tuple(sorted((x,y)))]
        boundary_edges.extend(((x,mid),(mid,y)))
    nodes=np.vstack((mesh.nodes,mesh.nodes[edges].mean(axis=1)))
    boundary=np.zeros(len(nodes),dtype=bool)
    boundary[boundary_edges]=True
    return Mesh2D(nodes,triangles,boundary,np.asarray(boundary_edges),
                  np.repeat(mesh.boundary_edge_tags,2))


def reflect_airfoil(mesh):
    tags=mesh.boundary_edge_tags.copy()
    tags[mesh.boundary_edge_tags=='airfoil_upper']='airfoil_lower'
    tags[mesh.boundary_edge_tags=='airfoil_lower']='airfoil_upper'
    return replace(mesh,nodes=mesh.nodes*[1,-1],triangles=mesh.triangles[:,[0,2,1]],
                   boundary_edges=mesh.boundary_edges[:,::-1],boundary_edge_tags=tags)


def signed_areas(mesh):
    tri=mesh.nodes[mesh.triangles]
    a,b=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    area=(a[:,0]*b[:,1]-a[:,1]*b[:,0])/2
    if not np.isfinite(area).all() or area.min() <= 0:
        raise ValueError('nonpositive or nonfinite cell orientation')
    return area
