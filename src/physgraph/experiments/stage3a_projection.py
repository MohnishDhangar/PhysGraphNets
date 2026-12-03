"""Compare direct and iterative projection on identical, deliberately divergent fields."""
import json
from pathlib import Path
from shutil import copy2, copytree
from time import perf_counter

import numpy as np

from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.experiments.stage1_dfg import _metadata, geometry, postprocess, write_json
from physgraph.fem.iterative_velocity_projection import IterativePrescribedTraceProjection
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection


def probe(level, method, output):
    started = perf_counter()
    grid = geometry(dict(level=level, dt=.005, start=0, last=1))
    monitor = ScreenChecks(grid.space,grid.case)
    fixed = np.unique(np.concatenate(list(monitor.fixed.values())))
    kind = {'direct':PrescribedTraceVelocityProjection,'iterative':IterativePrescribedTraceProjection}[method]
    t = .02
    rhs = .01*np.random.default_rng(615).standard_normal((len(grid.space.points),2))
    for tag, ids in monitor.fixed.items():
        rhs[ids] = grid.case.boundary_velocity[tag](grid.space.points[ids],t)
    setup = perf_counter()
    project = kind(monitor.ops,fixed)
    seconds = perf_counter()-setup
    times = []
    for _ in range(3):
        tick = perf_counter()
        result = project.project(rhs)
        times.append(perf_counter()-tick)
    rows = monitor.check(result,np.zeros(len(grid.mesh.nodes)),t)
    if rows['boundary_error'] > 1e-12 or rows['weak_divergence'] > 1e-8:
        raise ValueError('projection continuity/trace diagnostic failed')
    np.save(output/'field.npy',result,allow_pickle=False)
    write_json(output/'metrics.json',dict(level=level, method=method, factor_setup_s=seconds, solve_s=times,
        steps=getattr(project,'iterations',None), true_residual=getattr(project,'true_residual',None),
        diagnostics=rows, case='DFG seeded deterministic velocity perturbation, projection only',
        **_metadata(grid,started,[])))


def compare(direct, iterative):
    first, second = (np.load(Path(item)/'field.npy',allow_pickle=False) for item in (direct,iterative))
    difference = float(np.max(np.abs(first-second)))
    return dict(max_abs_difference=difference, passed=difference <= 1e-9)


def replay(request, output, method):
    """Preserve the input request and apply the same output contract in a new tree."""
    output.mkdir(parents=True)
    copy2(request/'integration.json', output/'integration.json')
    copytree(request/'native', output/'native')
    spec = json.loads((output/'integration.json').read_text())['spec']
    kind = {'direct': PrescribedTraceVelocityProjection,
            'iterative': IterativePrescribedTraceProjection}[method]
    postprocess(spec, output, projector_factory=kind)
