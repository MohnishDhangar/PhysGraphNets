from pathlib import Path

import pytest

from physgraph.experiments.stage3b.seals import read
from physgraph.teacher.case import Channel
from physgraph.teacher.delivery import UserDelivery,verify_user
from physgraph.teacher.mesh import generate
from physgraph.teacher.trajectory import Domain,frame,run


def test_user_request_reproduces_native_outputs(tmp_path):
    pytest.importorskip('dolfinx')
    spec=Path(__file__).resolve().parents[1]/'configs/teacher/ellipse.json'
    case=Channel(spec)
    mesh=tmp_path/'mesh.msh'
    generate(case,'A',mesh)
    domain=Domain(case,mesh)
    native,user=(tmp_path/name for name in ('native','user'))
    run(case,mesh,native,last=6,domain=domain)
    run(case,mesh,user,last=6,domain=domain,delivery=UserDelivery())
    expected=[(frame(native,r['step'],domain.contract),r) for r in read(native/'history.json')]
    verify_user(user,domain,expected)
    with (user/'result.npz').open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError,match='receipt'):
        verify_user(user,domain,expected)
