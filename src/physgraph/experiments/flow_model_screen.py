"""Run a common-mesh flow benchmark with pinned FEM labels and local graph models."""
from dataclasses import asdict
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter

import numpy as np
import torch

from physgraph.core.types import Mesh2D
from physgraph.evaluation.flow_model_screen import ScreenChecks, score_screen
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.fem.flow_transfer import field_interpolator
from physgraph.fem.prepared_bdf2 import PreparedBDF2
from physgraph.fem.split_flow import SplitFlow
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.velocity_projection import DiagonalMassVelocityProjection, PrescribedTraceVelocityProjection
from physgraph.io.flow_archive import _save
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.quality import mesh_quality
from physgraph.models.flow_model_screen import FlowGraph, ScreenGraphNetwork
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import array_frames, file_sha256
from physgraph.training.flow_model_screen import train_screen_model

FINE_MODES = ('fine_bdf2', 'fine_oseen', 'fine_oseen_projected')
SCHEMES = {'meshgraph': 'direct', 'physics_graph': 'laplace_rk2', 'coarse_graph': 'reconstruct'}


def _case(settings):
    return CylinderFlowCase(**(settings | {'center': tuple(settings['center'])}))


def _solver(mesh, case, dt):
    return SplitFlow(mesh, dt=dt, viscosity=case.viscosity, boundary_velocity=case.boundary_velocity,
                     oseen=True, direct=True, lagged_factor=True, scalar_momentum=True)


def _read_seeds(path, config, coarse):
    dt, sample = config['reference_dt'], config['sample_dt']
    stride = round(sample/dt)
    windows = [(round(first/dt), round(last/dt)) for first, last in config['horizons']]
    with np.load(path, allow_pickle=False) as archive:
        data = json.loads(str(archive['metadata']))
        times = archive['times']
        edges = archive['boundary_edges']
        nodes = archive['nodes']
        mesh = Mesh2D(nodes, archive['triangles'], np.isin(np.arange(len(nodes)), edges),
                      edges, archive['boundary_edge_tags'])
        if (not np.array_equal(times, dt*np.arange(len(times))) or
                not np.array_equal(archive['pressure_times'], times[1:]) or
                not _case(data['case']).matches_published_case):
            raise ValueError('reference case, field availability, or time grid changed')
    targets = [step for a,b in windows for step in range(a+stride,b+1,stride)]
    previous = stride if coarse else 1
    velocity_ids = targets+[index for a,_ in windows for index in (a, max(0,a-previous))]
    u = array_frames(path, 'velocity', velocity_ids)
    p = array_frames(path, 'pressure', [i-1 for i in targets+[a for a,_ in windows if a]])
    return mesh, [dict(start=a, previous=u[a], older=u[max(0,a-previous)],
                       prior=p[a-1] if a else np.zeros(len(nodes)),
                       times=times[a+stride:b+1:stride],
                       truth={name: np.asarray([fields[i-offset] for i in range(a+stride,b+1,stride)])
                              for name, fields, offset in (('velocity',u,0),('pressure',p,1))})
                  for a,b in windows]


def _paired_training(case, config, output):
    dt = config['sample_dt']
    fine, coarse = [_solver(cylinder_flow_mesh(case, config[key]), case, dt)
                    for key in ('fine_level','coarse_level')]
    graph = FlowGraph(fine.space, case)
    pu = field_interpolator(coarse.space, fine.space.points, 2)
    pp = field_interpolator(coarse.space, fine.space.mesh.nodes, 1)
    direct, decoder, times, states, controls = [], [], [], [], []
    previous = graph.join(*fine.fields())
    last = round(config['training_intervals'][-1][1]/dt)
    refresh_steps = max(1, round(config['factor_refresh_seconds']/dt))
    intervals = [(round(a/dt), round(b/dt)) for a,b in config['training_intervals']]
    for step in range(1,last+1):
        refresh = (step-1) % refresh_steps == 0
        fine.step(refresh_preconditioner=refresh)
        coarse.step(refresh_preconditioner=refresh)
        if any(a < step <= b for a,b in intervals):
            time = step*dt
            truth = graph.join(*fine.fields())
            if step % config['training_stride'] == 0:
                cu, cp = coarse.fields()
                control = graph.impose(graph.join(pu@cu, pp@cp), time)
                direct.append((graph, previous, truth, time))
                decoder.append((graph, control, truth, time))
                states.append(torch.stack((previous,truth)).numpy())
                controls.append(control.numpy())
                times.append(time)
            previous = truth
        elif any(step == a for a,_ in intervals):
            previous = graph.join(*fine.fields())
    _save(output, times=times, states=states, coarse_interpolants=controls, velocity_points=fine.space.points,
          velocity_connectivity=fine.space.cells, triangles=fine.space.mesh.triangles,
          pressure_points=fine.space.mesh.nodes)
    return direct, decoder, dict(case=asdict(case), file=output.name, sha256=file_sha256(output), frames=len(times))


def _initial_pressure(layout, seed):
    pressure = seed['prior'].copy()
    pressure[layout.pressure_to_native[layout.outlet_dofs]] = 0.
    return pressure


@torch.inference_mode()
def _run_arm(mode, case, fine_mesh, coarse_mesh, fine_seed, coarse_seed, config, dest, checkpoint,
             *, coarse_transfer=None, coarse_closure_factory=None, coarse_output_projection=False):
    start = perf_counter()
    sample, dt = config['sample_dt'], config['reference_dt']
    stride = round(sample/dt)
    space = taylor_hood_space(fine_mesh)
    monitor = ScreenChecks(space, case)
    monitor_setup = perf_counter()-start
    map_setup = 0.
    graph = FlowGraph(space, case) if checkpoint is not None or mode == 'persistence' else None
    model = None
    if checkpoint is not None:
        model = ScreenGraphNetwork(config['width'], SCHEMES[mode])
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        model.eval()
    if mode == 'fine_bdf2':
        solver = PreparedBDF2(fine_mesh, case, dt)
        solver.load_history(fine_seed['start'], fine_seed['previous'], fine_seed['older'], fine_seed['prior'])
    elif mode in ('fine_oseen', 'fine_oseen_projected'):
        solver = _solver(fine_mesh, case, dt)
        solver.load_history(fine_seed['start'], fine_seed['previous'], fine_seed['older'],
                            _initial_pressure(solver, fine_seed))
    elif mode in ('coarse_graph','coarse_native'):
        solver = _solver(coarse_mesh, case, sample)
        if 'pressure_datum' in coarse_seed:
            time = coarse_seed['start']*dt
            solver.load_timed_history(time, coarse_seed['previous'], max(0., time-sample), coarse_seed['older'],
                coarse_seed['prior'] if time else None, pressure_datum=coarse_seed['pressure_datum'])
        else:
            solver.load_history(coarse_seed['start']//stride, coarse_seed['previous'], coarse_seed['older'],
                                _initial_pressure(solver, coarse_seed))
        tick = perf_counter()
        if coarse_transfer is None:
            pu = field_interpolator(solver.space, space.points, 2)
            pp = field_interpolator(solver.space, fine_mesh.nodes, 1)
        else:
            pu, pp = coarse_transfer(solver.space, space)
        map_setup = perf_counter()-tick
    else:
        state = graph.join(fine_seed['previous'], fine_seed['prior'])
    closure = None
    if coarse_closure_factory is not None:
        if mode != 'coarse_native':
            raise ValueError('momentum closure requires the native coarse Oseen arm')
        closure = coarse_closure_factory(solver.space)
    projector = None
    project_setup = perf_counter()
    if coarse_output_projection and mode != 'coarse_native':
        raise ValueError('coarse output projection requires the native coarse arm')
    if mode == 'fine_oseen_projected' or coarse_output_projection:
        projection_type = (DiagonalMassVelocityProjection if coarse_output_projection == "diagonal"
                           else PrescribedTraceVelocityProjection)
        projector = projection_type(monitor.ops, np.concatenate(list(monitor.fixed.values())))
    project_setup = perf_counter()-project_setup if projector is not None else 0.
    setup = perf_counter()-start
    times = fine_seed['times']
    velocity, pressure, diagnostics = [], [], []
    reconstruction = checks = advance = projection = closure_s = 0.
    for index, time in enumerate(times):
        tick = perf_counter()
        if mode in FINE_MODES:
            for sub in range(stride):
                if mode == 'fine_bdf2':
                    solver.step()
                else:
                    solver.step(refresh_preconditioner=index == sub == 0)
            u, p = solver.fields()
        elif mode in ('coarse_graph','coarse_native'):
            refresh_steps = max(1, round(config['factor_refresh_seconds']/sample))
            step = solver.step(closure=closure, refresh_preconditioner=index % refresh_steps == 0)
            closure_s += step['closure_s'] if closure is not None else 0.
            uc, pc = solver.fields()
            advance += perf_counter()-tick
            tick = perf_counter()
            u, p = pu@uc, pp@pc
            if model is not None:
                state = model(graph, graph.join(u,p), float(time), sample)
                u, p = state[:,:2].numpy(), state[:graph.np,2].numpy()
            else:
                for tag, ids in monitor.fixed.items():
                    u[ids] = case.boundary_velocity[tag](space.points[ids], float(time))
            reconstruction += perf_counter()-tick
        else:
            state = (graph.impose(state,float(time)) if model is None
                     else model(graph,state,float(time),sample))
            u, p = state[:,:2].numpy(), state[:graph.np,2].numpy()
        if mode not in ('coarse_graph', 'coarse_native'):
            advance += perf_counter()-tick
        if projector is not None:
            tick = perf_counter()
            u = projector.project(u)
            projection += perf_counter()-tick
        tick = perf_counter()
        if not np.isfinite(u).all() or not np.isfinite(p).all():
            raise RuntimeError(f'nonfinite field at t={time:g}')
        velocity.append(u)
        pressure.append(p)
        diagnostics.append(monitor.check(u,p,time))
        checks += perf_counter()-tick
    continued = perf_counter()-start
    prediction = dict(velocity=np.asarray(velocity), pressure=np.asarray(pressure))
    _save(dest, **prediction, velocity_times=times, pressure_times=times)
    return dict(mode=mode, status='completed', online_seconds=perf_counter()-start, setup_seconds=setup,
                solve_checks_seconds=continued-setup, output_seconds=perf_counter()-start-continued,
                stages=dict(monitor_setup_s=monitor_setup, transfer_setup_s=map_setup,
                            other_setup_s=setup-monitor_setup-map_setup-project_setup,
                            projection_setup_s=project_setup, advance_s=advance,
                            reconstruct_s=reconstruction, projection_s=projection, checks_s=checks,
                            closure_s=closure_s),
                archive_bytes=dest.stat().st_size, diagnostics=diagnostics,
                capped_steps=0 if closure is None else closure.capped_steps,
                peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024), prediction


def _summarize(attempts, config):
    ranking = {}
    for mode in dict.fromkeys(a['mode'] for a in attempts):
        shelf = [a for a in attempts if a['mode']==mode]
        complete = (len(shelf) == config['repeats']*len(config['horizons']) and
                    all(a['status']=='completed' for a in shelf))
        entry = dict(complete=complete, accuracy_passed=complete and all(a['accuracy_passed'] for a in shelf))
        if complete:
            entry['median_seconds'] = median(a['online_seconds'] for a in shelf)
            entry['per_window_seconds'] = {str(i): median(a['online_seconds'] for a in shelf if a['window']==i)
                                           for i in range(len(config['horizons']))}
            for key in ('fields','observables'):
                entry[key] = {name:max(a[key][name] for a in shelf) for name in shelf[0][key]}
        ranking[mode] = entry
    usable = [mode for mode, r in ranking.items() if r['accuracy_passed']]
    best = min(usable,key=lambda mode:ranking[mode]['median_seconds'],default=None)
    baseline = min((mode for mode in usable if mode not in SCHEMES),
                   key=lambda mode:ranking[mode]['median_seconds'],default=None)
    for mode in SCHEMES:
        candidate = ranking.get(mode)
        if baseline and candidate and candidate['accuracy_passed']:
            per = [classical/candidate['per_window_seconds'][i]
                   for i,classical in ranking[baseline]['per_window_seconds'].items()]
            candidate.update(speedup_by_window=per, advances=min(per)>=config['minimum_speedup'])
    return dict(ranking=ranking, fastest_accurate=best, fastest_accurate_classical=baseline,
                advanced=[mode for mode,r in ranking.items() if r.get('advances',False)])


def run_flow_model_screen(*, protocol, archive_root, output, numerical_followup=False):
    start = perf_counter()
    protocol, source, output = Path(protocol), Path(archive_root), Path(output)
    digest = file_sha256(protocol)
    if protocol.with_suffix('.sha256').read_text().split() != [digest,protocol.name]:
        raise ValueError('model screen protocol checksum mismatch')
    config = json.loads(protocol.read_text())
    launch = environment_manifest()
    if launch['git_dirty'] is not False or config['schema'] != 1:
        raise ValueError('model screen requires the committed protocol')
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('model screen requires a fresh output directory')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config.update(config_sha256=digest,runtime=_runtime_identity(), numerical_followup=numerical_followup)
    fine_path, coarse_path = [source/f'level{config[key]}_dt{config["reference_dt"]:g}'/'trajectory.npz'
                             for key in ('fine_level','coarse_level')]
    fine_mesh, fine_seeds = _read_seeds(fine_path,config,False)
    coarse_mesh, coarse_seeds = _read_seeds(coarse_path,config,True)
    case = CylinderFlowCase()
    space = taylor_hood_space(fine_mesh)
    monitor = ScreenChecks(space,case)
    config['input_sha256'] = {str(path.resolve()):file_sha256(path) for path in (fine_path,coarse_path)}
    config['dofs'] = dict(velocity=2*len(space.points),pressure=len(fine_mesh.nodes))
    metrics = dict(status='running',mesh_quality=mesh_quality(fine_mesh),training_fixtures=[],training={},attempts=[])

    def record():
        if environment_manifest()['source_sha256'] != launch['source_sha256']:
            raise RuntimeError('source changed during the fixed model screen')
        return write_manifest(output/'manifest.json',config,metrics,perf_counter()-start)

    record()
    if numerical_followup:
        modes = FINE_MODES
    else:
        examples, decoder = [], []
        for i, settings in enumerate(config['training_cases']):
            training = _case(settings)
            if training.matches_published_case or config['training_cases'].count(settings) != 1:
                raise ValueError('training and held-out geometries must be disjoint')
            tick = perf_counter()
            try:
                direct, reconstruction, evidence = _paired_training(training,config,output/f'train_data_{i}.npz')
            except Exception as exc:
                metrics.update(status='failed_training_fixture', reason=f'{type(exc).__name__}: {exc}',
                               failed_training_case=asdict(training))
                record()
                raise
            examples.extend(direct)
            decoder.extend(reconstruction)
            metrics['training_fixtures'].append(dict(evidence,seconds=perf_counter()-tick))
            record()
        for mode, scheme in SCHEMES.items():
            tick = perf_counter()
            model, losses = train_screen_model(decoder if mode=='coarse_graph' else examples,
                scheme=scheme,width=config['width'],seed=config['seed'],epochs=config['epochs'],dt=config['sample_dt'])
            path = output/f'{mode}.pt'
            torch.save(model.state_dict(),path)
            metrics['training'][mode] = dict(checkpoint=path.name,sha256=file_sha256(path),losses=losses,
                                             seconds=perf_counter()-tick,
                                             parameters=sum(p.numel() for p in model.parameters()))
            record()
        modes = ('fine_bdf2','fine_oseen','coarse_native','persistence',*SCHEMES)
    for i, (fine,coarse) in enumerate(zip(fine_seeds,coarse_seeds,strict=True)):
        assert np.array_equal(fine['times'],coarse['times'])
        truth = fine['truth']
        truth_rows = [monitor.check(u,p,t) for t,u,p in zip(fine['times'],truth['velocity'],truth['pressure'])]
        for repeat in range(config['repeats']):
            for mode in (modes if repeat % 2 == 0 else reversed(modes)):
                tick = perf_counter()
                label = output/f'window{i}_{mode}_{repeat}.npz'
                checkpoint = output/metrics['training'][mode]['checkpoint'] if mode in SCHEMES else None
                try:
                    result, prediction = _run_arm(mode,case,fine_mesh,coarse_mesh,fine,coarse,config,label,checkpoint)
                    result.update(score_screen(space,case,prediction,truth,result['diagnostics'],truth_rows,config))
                except Exception as exc:
                    result = dict(mode=mode,status='failed',reason=f'{type(exc).__name__}: {exc}',
                                  elapsed_until_failure_s=perf_counter()-tick)
                metrics['attempts'].append(dict(result,window=i,repeat=repeat))
                record()
    metrics.update(_summarize(metrics['attempts'],config))
    metrics['status'] = 'screen_complete'
    return record()
