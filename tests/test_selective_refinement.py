"""Manufactured invariance and local conformity of conditional interventions."""
from pathlib import Path

import numpy as np
import pytest

from physgraph.foundation.meshes import HalfSegments,write_mesh
from physgraph.foundation.records import DT
from physgraph.foundation.selective import QuarterSegments,children,region,split,check
from physgraph.experiments.stage3b.geometry import refine
from physgraph.teacher.case import Channel
from physgraph.teacher.mesh import generate
from physgraph.teacher.trajectory import Domain

SPEC = Path(__file__).resolve().parents[1]/'configs/teacher/ellipse.json'


@pytest.mark.parametrize('mask',range(8))
def test_triangle_templates_are_positive_and_cyclic(mask):
    x = np.array([[0.,0.],[.4,.1],[-.1,.3]])
    nodes = np.vstack((x,(x+np.roll(x,-1,axis=0))/2))
    tri = np.array([0,1,2])
    mid = np.array([3+i if mask&(1<<i) else -1 for i in tri])
    cells = children(nodes,tri,mid)
    def canonical(c):
        return sorted(tuple(sorted(t)) for t in c)
    assert len(cells)==1+mask.bit_count()
    for rot in range(3):
        assert canonical(cells)==canonical(children(nodes,np.roll(tri,rot),np.roll(mid,rot)))
    q = nodes[np.array(cells)]
    areas = np.linalg.det(q[:,1:]-q[:,:1])
    assert min(areas)>0 and abs(areas.sum()-np.linalg.det(x[1:]-x[0]))<1e-14


@pytest.mark.parametrize('arm',['W','B'])
def test_local_splits_reproduce_polynomials(tmp_path,arm):
    path = tmp_path/'base.msh'
    case = Channel(SPEC,dt=DT)
    generate(case,'A',path)
    base = Domain(case,path)
    hp = tmp_path/'h1.msh'
    write_mesh(refine(base.mesh),case,hp)
    h1 = Domain(HalfSegments(SPEC,dt=DT),hp)
    mesh,witness = split(h1,region(h1.mesh,arm))
    path = tmp_path/'local.msh'
    write_mesh(mesh,case,path)
    child = Domain((HalfSegments if arm=='W' else QuarterSegments)(SPEC,dt=DT),path)
    proof = check(h1,child,witness,arm)
    assert proof['transition']>0
    assert proof['selected']<len(h1.mesh.triangles)//2
    with pytest.raises(ValueError,match='wrong region'):
        check(h1,child,witness,'B' if arm=='W' else 'W')
