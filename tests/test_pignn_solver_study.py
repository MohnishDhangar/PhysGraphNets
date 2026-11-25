import pytest
pytest.importorskip('torch')


def test_solver_scaling_smoke_records_convergence_and_cost(tmp_path):
    from physgraph.experiments.pignn_solvers import run_solver_scaling
    report = run_solver_scaling({
        'resolutions': [2],
        'cases': [{'name': 'square', 'instance': {'family': 'square'}}],
        'criteria': {'linear_rtol': 1e-9, 'linear_atol': 1e-12,
                     'multigrid_rtol': 1e-6, 'max_vcycles': 20,
                     'fixed_jacobi_steps': 2, 'coarse_size': 8, 'coarse_fraction': .5}},
        tmp_path/'study')
    assert report['metrics']['status'] == 'TESTED'
    row = report['metrics']['rows'][0]
    assert row['free_dofs'] == 1
    assert row['solvers']['cg_zero']['converged']
    assert row['solvers']['multilevel_pcg_zero']['converged']
    assert row['solvers']['jacobi_zero']['iterations'] == 2
    assert (tmp_path/'study/solver_scaling.png').is_file()
