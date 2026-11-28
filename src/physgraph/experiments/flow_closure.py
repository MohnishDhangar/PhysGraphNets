"""Measure a graph closure in a self-evolving coarse cylinder simulation."""
from dataclasses import asdict
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from physgraph.evaluation.split_flow import SplitCylinderDiagnostics
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.fem.flow_operators import FlowOperators
from physgraph.fem.flow_transfer import fe_error, field_interpolator, field_mass, obstacle_mask
from physgraph.fem.navier_stokes import solve_navier_stokes
from physgraph.fem.split_flow import SplitFlow
from physgraph.fem.stokes import taylor_hood_space
from physgraph.io.flow_archive import _save
from physgraph.io.manifest import write_manifest
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.quality import mesh_quality
from physgraph.mesh.structured import unit_square_mesh
from physgraph.models.flow_closure import MomentumClosure, MomentumGraph
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256
from physgraph.evaluation.cylinder_flow import cylinder_history
from physgraph.training.flow_closure import fit_momentum_closure


def _defect_labels(coarse, fine, prolong, restrict, states):
    fine_load = fine.convection(states.T.ravel()).reshape(2, -1).T
    coarse_load = coarse.convection((restrict@states).T.ravel()).reshape(2, -1).T
    defect = prolong.T@fine_load-coarse_load
    # Antisymmetric edge fluxes have zero action on a constant test velocity.
    # Remove the net unresolved force before learning, using positive area shares.
    areas = coarse.weights.sum(axis=1)
    weights = np.bincount(coarse.space.cells.ravel(),
                          weights=np.repeat(areas/6., 6), minlength=coarse.nv)
    net = defect.sum(axis=0)
    return defect-(weights/weights.sum())[:, None]*net, net


def manufactured_transfer_check():
    coarse = taylor_hood_space(unit_square_mesh(3))
    fine = taylor_hood_space(unit_square_mesh(6))
    prolong = field_interpolator(coarse, fine.points, 2)
    restrict = field_interpolator(fine, coarse.points, 2)
    x, y = fine.points.T
    polynomial = np.column_stack((x*x, -2*x*y))
    coarse_ops, fine_ops = (FlowOperators(space, .001, quadrature_order=5, viscous_form='laplacian')
                            for space in (coarse, fine))
    label, net = _defect_labels(coarse_ops, fine_ops, prolong, restrict, polynomial)
    error = float(max(np.max(np.abs(label)), np.max(np.abs(net))))
    return dict(max_dual_defect=error, tolerance=1e-12, passed=error <= 1e-12)


def _reference(case, fine_mesh, dt, steps, output):
    tick = perf_counter()
    trajectory = solve_navier_stokes(fine_mesh, case.zero, case.boundary_velocity, case.zero, dt=dt, steps=steps,
                                     viscosity=case.viscosity, tractions=case.tractions,
                                     dirichlet_tags=case.dirichlet_tags, viscous_form='laplacian',
                                     quadrature_order=4, linear_backend='mumps')
    history = cylinder_history(trajectory, case)['rows']
    _save(output, velocity=trajectory.velocity, pressure=trajectory.pressure,
          velocity_times=trajectory.times, pressure_times=trajectory.times[1:])
    return trajectory, history, perf_counter()-tick


class BoundedClosure:
    """Add a capped conservative load or fail visibly outside the frozen scope."""

    def __init__(self, graph, model, case, fraction, horizon_time):
        self.graph, self.model, self.case = graph, model, case
        self.fraction, self.horizon_time = fraction, horizon_time
        self.capped_steps = 0

    @torch.inference_mode()
    def __call__(self, solver):
        if float(solver.time.value) > self.horizon_time+1e-12:
            raise ValueError('graph closure requested outside its development horizon')
        native = solver.previous.x.array.reshape(-1, 2)
        if solver.step_number:
            native = 2*native-solver.older.x.array.reshape(-1, 2)
        state = native[solver.velocity_to_canonical]
        features = self.graph.features(state, self.case.peak_speed, self.case.viscosity,
                                       float(solver.time.value)/self.case.duration)
        load = (self.model(self.graph, features)*self.model.load_scale).numpy()
        limit = self.fraction*np.linalg.norm(solver.advection_rhs.array)
        norm = np.linalg.norm(load)
        if norm > limit:
            self.capped_steps += 1
            load *= limit/norm
        if np.linalg.norm(load.sum(axis=0)) > 1e-12*max(1., norm):
            raise RuntimeError('graph load is not conservative')
        return load


def _rollout(case, mesh, query_space, dt, steps, cfg, dest, mode, checkpoint=None):
    tick = perf_counter()
    solver = SplitFlow(mesh, dt=dt, viscosity=case.viscosity, boundary_velocity=case.boundary_velocity)
    diagnostic = SplitCylinderDiagnostics(solver, case)
    u_map = field_interpolator(solver.space, query_space.points, 2) if mesh is not query_space.mesh else None
    p_map = field_interpolator(solver.space, query_space.mesh.nodes, 1) if mesh is not query_space.mesh else None
    closure = None
    if checkpoint is not None:
        if case.peak_speed not in cfg['development_peak_speeds']:
            raise ValueError('physical identity is outside the development protocol')
        model = MomentumClosure()
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        closure = BoundedClosure(MomentumGraph(solver.space), model.eval(), case, cfg['load_norm_fraction'], steps*dt)
    setup = perf_counter()-tick
    us, ps, rows = [np.zeros((len(query_space.points), 2))], [], []
    start = perf_counter()
    for _ in range(steps):
        def measure():
            u, p = solver.fields()
            row = diagnostic.measure(u, p)
            row['peak_speed'] = float(np.max(np.linalg.norm(u, axis=1)))
            if u_map is not None:
                sample_tick = perf_counter()
                u, p = u_map@u, p_map@p
                row['reconstruction_s'] = perf_counter()-sample_tick
            us.append(u)
            ps.append(p)
            return row

        row = solver.step(closure=closure, diagnostics=measure)
        # Early abort on common numerical guards. No cross-scheme restart is assumed.
        if (row['peak_speed'] > cfg['max_speed_factor']*case.peak_speed
            or abs(row['net_flux']) > cfg['max_net_flux_fraction']*case.peak_speed*case.height
            or row['weak_divergence'] > cfg['max_weak_divergence']
            or not np.isfinite(us[-1]).all() or not np.isfinite(ps[-1]).all()):
            raise RuntimeError(f'{mode} failed runtime physics checks at t={row["time"]}')
        rows.append(row)
    advance = perf_counter()-start
    serialization = perf_counter()
    times = dt*np.arange(steps+1)
    _save(dest, velocity=us, pressure=ps, velocity_times=times, pressure_times=times[1:])
    return dict(mode=mode, status='completed', seconds=perf_counter()-tick, setup_s=setup,
                advance_s=advance, serialization_s=perf_counter()-serialization,
                archive_bytes=dest.stat().st_size,
                capped_steps=closure.capped_steps if closure else 0,
                peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                rows=rows), np.asarray(us), np.asarray(ps)


def _score(result, us, ps, truth, history):
    u_mass, p_mass = field_mass(truth.space, 2), field_mass(truth.space, 1)
    pairs = (('velocity', u_mass, us[1:], truth.velocity[1:]),
             ('pressure', p_mass, ps, truth.pressure))
    time_errors = {key: [fe_error(mass, a, b) for a, b in zip(pred, real)] for key, mass, pred, real in pairs}
    scores = {key: float(np.sqrt(sum(row['l2']**2 for row in rows)/sum(row['reference_l2']**2 for row in rows)))
              for key, rows in time_errors.items()}
    observables = {}
    for key in ('drag', 'lift', 'pressure_difference'):
        value = np.array([row[key] for row in result['rows']])
        reference = np.array([row[key] for row in history])
        observables[key] = dict(rms=float(np.sqrt(np.mean((value-reference)**2))),
                                normalized_rms=float(np.linalg.norm(value-reference)/np.linalg.norm(reference)),
                                terminal_error=float(value[-1]-reference[-1]),
                                peak_time_difference_s=abs(result['rows'][int(value.argmax())]['time']
                                                           -history[int(reference.argmax())]['time']))
    result.update(time_errors=time_errors, field_relative_rms=scores, observables=observables,
                  terminal_errors={key: rows[-1] for key, rows in time_errors.items()})


def run_momentum_development(cfg, *, output, config_sha256):
    start = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('closure development requires a fresh output')
    ids = [speed for key in ('training_peak_speeds', 'development_peak_speeds', 'reserved_peak_speeds')
           for speed in cfg[key]]
    if len(ids) != len(set(ids)) or 1.5 not in cfg['reserved_peak_speeds'] or any(speed <= 0 for speed in ids):
        raise ValueError('expected disjoint positive physical identities and the published reserved identity')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = dict(cfg, config_sha256=config_sha256, runtime=_runtime_identity())
    metrics = dict(status='running', manufactured_transfer=manufactured_transfer_check(), cases=[])
    if not metrics['manufactured_transfer']['passed']:
        raise RuntimeError('manufactured dual transfer failed')
    examples = []

    def record():
        return write_manifest(output/'manifest.json', cfg, metrics, perf_counter()-start)

    for index, speed in enumerate(cfg['training_peak_speeds']+cfg['development_peak_speeds']):
        train = index < len(cfg['training_peak_speeds'])
        case = CylinderFlowCase(peak_speed=speed)
        steps, dt = cfg['steps'], cfg['dt']
        coarse_mesh, fine_mesh = (cylinder_flow_mesh(case, cfg[key]) for key in ('coarse_level', 'fine_level'))
        dest = output/f'peak_{speed:.2f}'
        dest.mkdir()
        truth_path = dest/'reference.npz'
        truth, history, seconds = _reference(case, fine_mesh, dt, steps, truth_path)
        coarse_space, fine_space = taylor_hood_space(coarse_mesh), truth.space
        entry = dict(identity=asdict(case), split='train' if train else 'development', reference_seconds=seconds,
                     reference_sha256=file_sha256(truth_path), reference_history=history,
                     mesh_quality={name: mesh_quality(space.mesh) for name, space in
                                   (('coarse', coarse_space), ('fine', fine_space))},
                     dofs={name: dict(velocity=2*len(space.points), pressure=len(space.mesh.nodes))
                           for name, space in (('coarse', coarse_space), ('fine', fine_space))})
        metrics['cases'].append(entry)
        if train:
            prolong = field_interpolator(coarse_space, fine_space.points, 2)
            restrict = field_interpolator(fine_space, coarse_space.points, 2,
                                          zero_extensions=obstacle_mask(coarse_space))
            coarse_ops, fine_ops = (FlowOperators(space, case.viscosity, quadrature_order=5, viscous_form='laplacian')
                                    for space in (coarse_space, fine_space))
            graph = MomentumGraph(coarse_space)
            removed = []
            for step in range(1, steps+1, cfg['sample_stride']):
                state = truth.velocity[step-1] if step == 1 else 2*truth.velocity[step-1]-truth.velocity[step-2]
                target, net = _defect_labels(coarse_ops, fine_ops, prolong, restrict, state)
                features = graph.features(restrict@state, speed, case.viscosity, step*dt/case.duration)
                examples.append((graph, features, torch.from_numpy(target)))
                removed.append(dict(time=step*dt, force=net.tolist()))
            entry['removed_net_dual_defect'] = removed
            record()
            continue
        checkpoint = output/'momentum_closure.pt'
        if not checkpoint.exists():
            fit_tick = perf_counter()
            model, loss = fit_momentum_closure(examples, seed=cfg['seed'], epochs=cfg['epochs'],
                                               learning_rate=cfg['learning_rate'])
            torch.save(model.state_dict(), checkpoint)
            metrics['training'] = dict(seconds=perf_counter()-fit_tick, samples=len(examples),
                                       losses=loss, checkpoint_sha256=file_sha256(checkpoint),
                                       parameters=sum(p.numel() for p in model.parameters()))
        entry['arms'] = []
        arms = [('fine-ipcs', fine_mesh, None), ('coarse-ipcs', coarse_mesh, None),
                ('coarse-pignn', coarse_mesh, checkpoint)]
        for mode, mesh, weights in (arms if index % 2 == 0 else reversed(arms)):
            attempt_tick = perf_counter()
            try:
                result, us, ps = _rollout(case, mesh, fine_space, dt, steps, cfg, dest/f'{mode}.npz', mode, weights)
                _score(result, us, ps, truth, history)
                result['accuracy_passed'] = (max(result['field_relative_rms'].values()) <= cfg['field_rms_tolerance']
                    and max(item['normalized_rms'] for item in result['observables'].values()) <= cfg['observable_history_tolerance'])
            except Exception as exc:
                result = dict(mode=mode, status='failed', reason=f'{type(exc).__name__}: {exc}',
                              seconds=perf_counter()-attempt_tick, accuracy_passed=False)
            entry['arms'].append(result)
            record()
    candidates, classical = [], []
    for case in (item for item in metrics['cases'] if item['split']=='development'):
        if any(arm['status']=='failed' for arm in case['arms']):
            case['invalid_attempts'] = [arm['mode'] for arm in case['arms'] if arm['status']=='failed']
        eligible = [dict(mode='reference-mumps', seconds=case['reference_seconds'])]
        eligible.extend(arm for arm in case['arms'] if arm['mode'] != 'coarse-pignn' and arm['accuracy_passed'])
        best = min(eligible, key=lambda arm: arm['seconds'])
        candidate = next(arm for arm in case['arms'] if arm['mode']=='coarse-pignn')
        case['best_accuracy_qualified_classical'] = best['mode']
        case['pignn_accuracy_passed'] = candidate['accuracy_passed']
        case['speedup'] = best['seconds']/candidate['seconds'] if candidate['status']=='completed' else None
        classical.append(best['seconds'])
        candidates.append(candidate['seconds'])
    metrics['gate'] = dict(classical_p95_s=float(np.quantile(classical, .95)),
                           pignn_p95_s=float(np.quantile(candidates, .95)),
                           median_speedup=float(np.median(np.array(classical)/np.array(candidates))),
                           all_accuracy_passed=all(case.get('pignn_accuracy_passed', True) for case in metrics['cases']))
    gate = metrics['gate']
    passed = (gate['all_accuracy_passed'] and gate['median_speedup'] >= cfg['min_median_speedup']
              and gate['pignn_p95_s'] <= gate['classical_p95_s'])
    metrics['status'] = 'development_passed' if passed else 'development_failed'
    return record()
