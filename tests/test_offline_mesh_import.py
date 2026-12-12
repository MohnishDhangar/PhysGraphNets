"""The offline format is deliberately narrower than general MSH 2.2."""
from pathlib import Path

import pytest
from physgraph.teacher.case import Channel
from physgraph.teacher.mesh import generate
from physgraph.foundation.geometry import import_linear


def test_named_physical_group_integrity(tmp_path):
    case = Channel(Path('configs/teacher/ellipse.json'))
    path = tmp_path/'mesh.msh'
    generate(case,'A',path)
    text = path.read_text()
    _,quality,_ = import_linear(case,path)
    assert quality['holes']==1
    first = text.splitlines()[5]
    for extra in (first, first.replace('1 1 ', '1 8 '), '2 7 "unmapped"'):
        path.write_text(text.replace('$PhysicalNames\n5\n','$PhysicalNames\n6\n'+extra+'\n'))
        with pytest.raises(ValueError, match='physical tag|group names'):
            import_linear(case,path)
    path.write_text(text+'$Nodes\n0\n$EndNodes\n')
    with pytest.raises(ValueError, match='MSH section'):
        import_linear(case,path)
