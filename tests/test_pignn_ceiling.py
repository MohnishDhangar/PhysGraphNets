"""Round 3 probes must agree with the original case-wise FE formulas."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.datasets.pignn_development import create_pool
from physgraph.experiments.pignn_fit_diagnostic import prepare
from physgraph.experiments.pignn_round3_integrity import laplace_stiffness, spectrum
from physgraph.training.pignn import data_loss, fit_input_normalization
from physgraph.training.pignn_ceiling import GraphBatch, case_weights


def test_batched_objectives_match_independent_cases():
    with cpu_runtime(1):
        pool, _ = create_pool({'train':{'seed':915,'per_family':2}},set())
        examples = [prepare(row,3,labels=True) for row in pool['train'][5:8]]
        samples = [e.sample for e in examples]
        normal = fit_input_normalization(samples,'identity_balanced')
        batch = GraphBatch(examples,normal,case_weights(examples,True))
        guesses = [s.operator.constrain(torch.linspace(.8,1.2,len(s.nodes),dtype=torch.float64)) for s in samples]
        field = torch.cat(guesses).requires_grad_()
        for kind, name in [('L0','potential'),('mass','mass'),('L2','sobolev')]:
            parts = [data_loss(s.operator.constrain(f),s,name) if kind=='L2' else s.operator.loss(f,name)
                     for f,s in zip([field[section] for section in batch.node_slices],samples)]
            actual = batch.case_losses(field,kind)
            torch.testing.assert_close(actual,torch.stack(parts),atol=1e-12,rtol=1e-12)
            found, = torch.autograd.grad(actual.sum(),field)
            expected, = torch.autograd.grad(torch.stack(parts).sum(),field)
            torch.testing.assert_close(found,expected,atol=1e-10,rtol=1e-12)


def test_spectrum_recovers_h1_and_prescribed_values():
    with cpu_runtime(1):
        pool, _ = create_pool({'train':{'seed':915,'per_family':1}},set())
        example = prepare(pool['train'][0],5)
        matrix = laplace_stiffness(example)
        residual = example.fem.values.copy()
        residual[example.sample.operator.free] += .1
        result = spectrum(example,matrix,[residual])[0]
        h1 = example.errors(residual)[1]
        ref_h1 = example.fem.values@(matrix@example.fem.values)
        assert result['h1_error_squared'] == pytest.approx(h1*h1*ref_h1)
        for kind in ('power_fraction','h1_squared_fraction'):
            assert sum(row[kind] for row in result['bands'].values()) == pytest.approx(1.)
        residual[example.sample.operator.prescribed] += .1
        with pytest.raises(ValueError,match='prescribed'):
            spectrum(example,matrix,[residual])


def test_diversity_keeps_exposure_and_wider_boundary_classes():
    from collections import Counter
    import json
    from pathlib import Path

    from physgraph.experiments.pignn_round3_diversity import exposure_orders, wider_instances

    config = json.loads((Path(__file__).resolve().parents[1]/'experiments/scalar_round3_diversity.json').read_bytes())
    orders = exposure_orders(config['schedule_levels'],config['schedule_repeats'])
    assert Counter(orders['interleaved']) == Counter(orders['curriculum']) == {3:30,5:30,7:30}
    assert orders['curriculum'] == sorted(orders['curriculum'])
    pool, _ = create_pool({'train':{'seed':915,'per_family':2}},set())
    original = pool['train']
    widened = wider_instances(original,config['wider'],{row['identity'] for row in original})
    for one,two in zip(original,widened):
        assert (one['family'],one['category']) == (two['family'],two['category'])
        for n in (3,5,7,9):
            assert prepare(two,n).sample.identity == two['identity']
    with pytest.raises(ValueError,match='overlaps'):
        wider_instances(original,config['wider'],{widened[-1]['identity']})


def test_ceiling_accepts_a_fresh_integrity_audit_only_from_matched_sources(tmp_path):
    import hashlib
    import json

    from physgraph.experiments.pignn_round3_ceiling import verify_integrity

    receipt = tmp_path/'manifest.json'
    metrics = dict(A1=[{}]*6, A2=[{}]*7, A3_spectral=[{}]*240,
                   A3_jacobi=[{}]*1200, A4=[{}]*60, test_evaluated=False)
    audit = dict(git_dirty=False,source_sha256='source',config={'config_sha256':'config'},metrics=metrics)
    receipt.write_text(json.dumps(audit))
    assert verify_integrity(receipt,'config','source') == hashlib.sha256(receipt.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='same clean source'):
        verify_integrity(receipt,'config','changed source')
    metrics['A3_spectral'].pop()
    receipt.write_text(json.dumps(audit))
    with pytest.raises(ValueError,match='complete'):
        verify_integrity(receipt,'config','source')


@pytest.mark.parametrize('operator_features',[False,True])
def test_lift_respects_constant_shift_of_mixed_reaction_problem(operator_features):
    from dataclasses import replace

    from physgraph.datasets.pignn import build_instance
    from physgraph.fem.elliptic import solve
    from physgraph.training.pignn import make_pignn_model, predict, prepare_sample

    with cpu_runtime(1):
        pool, _ = create_pool({'train':{'seed':915,'per_family':2}},set())
        row = pool['train'][6]
        identity, mesh, case = build_instance(row['specification'],5)
        problem = case.problem
        shift = 1.375
        shifted = replace(problem, forcing=lambda points: problem.forcing(points)+shift*problem.reaction(points),
                          boundary=replace(problem.boundary,dirichlet=lambda points: problem.boundary.dirichlet(points)+shift))
        kwargs = dict(energy_limit=0,geometry_features=True,boundary_lifting=True,operator_features=operator_features)
        original = prepare_sample(identity,mesh,problem,**kwargs)
        moved = prepare_sample('shifted',mesh,shifted,**kwargs)
        assert original.target is None and original.operator.cholesky is None
        torch.testing.assert_close(original.nodes,moved.nodes,atol=2e-12,rtol=2e-12)
        torch.testing.assert_close(original.edges,moved.edges,atol=0,rtol=0)
        model = make_pignn_model(8,2,'general_global',node_features=original.nodes.shape[1],edge_features=original.edges.shape[1])
        normal = fit_input_normalization([original],'identity_balanced')
        a,b = (predict(model,sample,normal) for sample in (original,moved))
        torch.testing.assert_close(b-a,torch.full_like(a,shift),atol=2e-12,rtol=2e-12)
        torch.testing.assert_close(b[moved.operator.prescribed],moved.operator.values[moved.operator.prescribed],atol=0,rtol=0)
        torch.testing.assert_close(original.operator.residual(a),moved.operator.residual(b),atol=2e-12,rtol=2e-12)
        np.testing.assert_allclose(solve(mesh,shifted).values-solve(mesh,problem).values,shift,atol=2e-12)
        example = prepare(row,5,boundary_lifting=True)
        batch = GraphBatch([example],normal if not operator_features else fit_input_normalization([example.sample],'identity_balanced'),[1.])
        if not operator_features:
            torch.testing.assert_close(batch(model),a)
