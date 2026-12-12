"""Limit memory by integrating disjoint blocks of the candidate's elements.

No retriangulation, search through solid or point cloud interpolation.
Retain global node indices when restricting the candidate cell list.
"""
from types import SimpleNamespace
import numpy as np

from physgraph.experiments.stage3b.scoring import Overlay
from physgraph.experiments.stage3b.geometry import signed_areas
from .records import require


def blocks(left,right,block):
    for start in range(0,len(left.cells),block):
        sl = slice(start,start+block)
        mesh = SimpleNamespace(nodes=left.mesh.nodes,triangles=left.mesh.triangles[sl])
        local = SimpleNamespace(mesh=mesh,points=left.points,cells=left.cells[sl])
        overlay = Overlay(local,right)
        require(abs(overlay.area-signed_areas(mesh).sum())<1e-11,'incomplete tile')
        yield overlay
        del overlay


def integrate(a,b,block):
    left,right = a.domain.space,b.domain.space
    weights = dict(bulk=0.,wake=0.,near_body=0.)
    totals = {z+'.'+k:np.zeros(len(a.samples)) for z in weights for k in ('velocity','pressure')}
    for op in blocks(left,right,block or len(left.cells)):
        x,y = op.xy.T
        zones = dict(bulk=np.ones(len(x),bool),wake=(x>.28)&(x<1)&(abs(y-.2)<.1),
                     near_body=np.linalg.norm(op.xy-a.domain.case.center,axis=1)<.11)
        w = {k:op.weights[m] for k,m in zones.items()}
        for key in weights:
            weights[key] += w[key].sum()
        for j in range(len(a.samples)):
            u,v = a.state(j),b.state(j)
            for i,k in enumerate(('velocity','pressure')):
                delta = op.maps[0][i]@u[k]-op.maps[1][i]@v[k]
                sq = np.sum(delta.reshape(len(x),-1)**2,axis=1)
                for name,m in zones.items():
                    totals[name+'.'+k][j] += w[name]@sq[m]
        del op
    area = float(weights['bulk'])
    excluded = [float(signed_areas(s.mesh).sum()-area) for s in (left,right)]
    require(max(map(abs,excluded))<1e-10 and min(weights.values())>0, 'incomplete common domain')
    return area,excluded,{k:np.sqrt(v/weights[k.split('.')[0]]) for k,v in totals.items()}
