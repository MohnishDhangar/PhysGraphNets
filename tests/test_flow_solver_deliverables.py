
import numpy as np
import pytest

from physgraph.datasets.cavity_pairs import load_pairs, prolongation, validate_split, write_pairs
from physgraph.experiments.cylinder_flow import run_cylinder_flow
from physgraph.experiments.cylinder_stream import run_streamed_cylinder
from physgraph.fem.stokes import taylor_hood_space
from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.verification.fenicsx import FEniCSxUnavailable, require_fenicsx


def test_dataset_physical_split_and_checksum(tmp_path):
    row = dict(rayleigh=750, prandtl=.71, split='train', coarse=2, fine=4)
    with pytest.raises(ValueError, match='identity'):
        validate_split([row, dict(row, split='development', coarse=4, fine=8)])
    output = tmp_path/'pairs'
    data = write_pairs([row, dict(row, rayleigh=900, split='development')],
                       dt=.025, steps=2, output=output)
    assert len(list(load_pairs(output))) == 2
    file = output/data['cases'][0]['artifact']
    file.write_bytes(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        list(load_pairs(output))


def test_graph_reconstruction_preserves_traces_and_mean():
    torch = pytest.importorskip('torch')
    from physgraph.models.cavity import CavityReconstruction, cavity_graph

    c = taylor_hood_space(tagged_unit_square_mesh(2))
    f = taylor_hood_space(tagged_unit_square_mesh(4))
    cg, fg = cavity_graph(c), cavity_graph(f)
    interpolator = prolongation(c, f.points).tocoo()
    mapping = torch.sparse_coo_tensor(np.vstack((interpolator.row, interpolator.col)),
                                      interpolator.data, interpolator.shape).coalesce()
    expected = f.points[:, 0]**2
    np.testing.assert_allclose(interpolator@c.points[:, 0]**2, expected, rtol=0., atol=1e-14)
    coarse = np.column_stack((np.zeros((len(c.points), 3)), 1-c.points[:, 0]))
    fields = torch.from_numpy(coarse)
    raised = torch.sparse.mm(mapping, fields)
    for hierarchy in (False, True):
        model = CavityReconstruction(4, 2, two_level=hierarchy, field_scale=np.ones(4), correction_scale=np.ones(4))
        state = model(cg, fg, mapping, fields, raised, torch.ones(3, dtype=torch.float64))
        torch.testing.assert_close(state[fg.fixed], raised[fg.fixed], atol=1e-14, rtol=0.)
        assert abs(float((fg.weights@state[:len(fg.weights), 2]).detach())) < 1e-14
        state.square().mean().backward()


def test_streamed_dfg_resumes_and_matches_full_history(tmp_path):
    options = dict(level=2, dt=.02)
    before = run_streamed_cylinder(output=tmp_path/'stream', chunk_steps=1, final_time=.02, **options)
    assert before['metrics']['archive']['completed_steps'] == 1
    streamed = run_streamed_cylinder(output=tmp_path/'stream', chunk_steps=1, final_time=.04,
                                     resume=True, **options)
    full = run_cylinder_flow(output=tmp_path/'full', final_time=.04, **options)
    assert streamed['metrics']['archive'] == {'completed_steps': 2, 'chunks': 2}
    assert streamed['metrics']['history'] == full['metrics']['history']
    assert streamed['metrics']['published']['status'] == 'not_assessed'


def test_independent_dfg_does_not_restart_bdf2_at_chunks(tmp_path):
    try:
        require_fenicsx()
    except FEniCSxUnavailable as exc:
        pytest.skip(str(exc))
    report = run_streamed_cylinder(output=tmp_path/'stream', level=2, dt=.02, final_time=.06,
                                   chunk_steps=1, external=True)
    assert report['metrics']['fenicsx']['steps_compared'] == 3
    assert report['metrics']['fenicsx']['passed']
