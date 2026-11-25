"""Paired CPU experiments using distinct worker processes for method RSS."""
from collections import defaultdict
import csv
from dataclasses import replace
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from physgraph.datasets.pignn import build_instance
from physgraph.datasets.pignn_development import create_pool
from physgraph.experiments.scalar_ritz_cases import case_meshes, inference_inputs
from physgraph.fem.assembly import assemble
from physgraph.fem.elliptic import prepare_elliptic_forcing, solve, solve_reduced
from physgraph.fem.operators import reduce_system
from physgraph.io.manifest import environment_manifest, write_manifest


ROOT = Path(__file__).resolve().parents[3]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path):
    return json.loads(path.read_bytes())


def _write(path, data):
    with path.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')


def _csv(path, rows):
    with path.open('w',newline='') as f:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _plan(config, archive, qualification, checkpoints):
    previous = _json(ROOT/'experiments/scalar_showcase_protocol.json')
    manifest = _json(qualification/'development/manifest.json')
    pool_path = archive/'diagnostics/development_pool.json'
    if _sha(pool_path) != manifest['config']['pool_sha256']:
        raise ValueError('archived train and development pool checksum changed')
    pool = _json(pool_path)
    excluded = {row['identity'] for split in ('train','dev') for row in pool[split]}
    protected = [ROOT/name for name in previous['protected_protocols']]+[qualification/'locked/protocol.json']
    for path in protected:
        receipt = path.with_suffix('.sha256')
        if receipt.exists() and receipt.read_text().split()[0] != _sha(path):
            raise ValueError(f'protected protocol checksum mismatch: {path}')
        protocol = _json(path)
        excluded.update(build_instance(row['instance'],protocol['resolutions'][0])[0] for row in protocol['cases'])
    if config['criteria'] != previous['criteria'] or config['seeds'] != sorted(checkpoints):
        raise ValueError('benchmark must use the frozen accuracy gates and every seed')
    cases,pool_sha = create_pool({'benchmark':dict(seed=config['identity_generator_seed'],
        per_family=config['cold_cases_per_family'])},excluded)
    cold = cases['benchmark']
    counts = defaultdict(int)
    prepared = []
    for case in cold:
        family = case['family']
        if counts[family] < config['prepared_cases_per_family']:
            prepared.append(case)
            counts[family] += 1
    return dict(config=config,resolved_cases_sha256=pool_sha,excluded_count=len(excluded),
                excluded_input_sha256={str(p):_sha(p) for p in [pool_path,*protected]},
                cold=cold,prepared=prepared,
                checkpoints={str(seed):dict(path=str(path.resolve()),sha256=digest)
                             for seed,(path,digest) in checkpoints.items()})


def _forcing(problem, amplitude):
    return lambda points: problem.forcing(points)+amplitude*np.sin(points[:,0])*np.cos(points[:,1])


def _field_key(index,n,seed,k):
    return f'{index}_{n}_{seed}_{k}.npy'


def _timing_trial(row, n, checkpoint, stages, amplitudes, method):
    # Import ML only in the Ritz worker. FEM's process RSS excludes Torch.
    start = perf_counter()
    if method == 'ritz':
        from physgraph.inference.ritz import RitzPredictor
        predictor = RitzPredictor.load(checkpoint['path'],checkpoint['sha256'])
    after_load = perf_counter()
    mesh,case,observed = case_meshes(row,n,observation=method=='ritz')
    after_mesh = perf_counter()
    problem = case.problem
    if stages == 'cold':
        if method == 'ritz':
            prepared = predictor.prepare(mesh,problem,**inference_inputs(row,observed))
        else:
            prepared = reduce_system(mesh,problem,assemble(mesh,problem))
        after_prepare = perf_counter()
        if method == 'ritz':
            fields = [predictor.predict_prepared(prepared)]
        else:
            fields = [solve_reduced(prepared)[1]]
        inference = [perf_counter()-after_prepare]
    else:
        if method == 'ritz':
            prepared = predictor.prepare_forcing(mesh,problem,**inference_inputs(row,observed))
            apply = lambda force:predictor.predict_forcing(prepared,force)
        else:
            prepared = prepare_elliptic_forcing(mesh,problem)
            apply = prepared.predict
        after_prepare = perf_counter()
        fields,inference = [],[]
        for amplitude in amplitudes:
            tick = perf_counter()
            fields.append(apply(_forcing(problem,amplitude)))
            inference.append(perf_counter()-tick)
    total = perf_counter()-start
    return fields,dict(nodes=len(mesh.nodes),triangles=len(mesh.triangles),checkpoint_load_s=after_load-start,
        mesh_s=after_mesh-after_load,prepare_s=after_prepare-after_mesh,setup_s=after_prepare-start,
        rhs_count=len(fields),inference_s=sum(inference),rhs_times_s=inference,total_s=total,
        seconds_per_rhs=total/len(fields))


def _worker_memory():
    status = Path('/proc/self/status')
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith('VmHWM:'):
                return dict(peak_rss_bytes=int(line.split()[1])*1024,
                            memory_source='Linux /proc/self/status VmHWM after exec')
    return dict(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                memory_source='getrusage high-water RSS, may include launcher peak')


def worker(plan_path, output, method, scenario):
    began = perf_counter()
    plan = _json(Path(plan_path))
    config = plan['config']
    output = Path(output)
    output.mkdir()
    # Import before the first timed operation, symmetrically excluding interpreter startup.
    if method == 'ritz':
        from physgraph.core.torch_runtime import cpu_runtime
        from physgraph.inference import ritz
        runtime = cpu_runtime(config['threads'])
    else:
        from contextlib import nullcontext
        runtime = nullcontext()
    seeds = config['seeds'] if method=='ritz' else [-1]
    timings = []
    with runtime, ZipFile(output/'fields.zip','w') as fields:
        for repetition in range(config['repetitions']):
            for i,row in enumerate(plan[scenario]):
                for n in config['resolutions']:
                    for seed in seeds:
                        checkpoint = plan['checkpoints'].get(str(seed))
                        values, timing = _timing_trial(row,n,checkpoint,scenario,config['forcing_amplitudes'],method)
                        timings.append(timing | dict(method=method,scenario=scenario,repetition=repetition,
                            case_index=i,identity=row['identity'],family=row['family'],boundary_mode=row['category'],
                            n=n,seed=seed))
                        if repetition == 0:
                            for k,value in enumerate(values):
                                buffer = BytesIO()
                                np.save(buffer,value,allow_pickle=False)
                                fields.writestr(_field_key(i,n,seed,k),buffer.getvalue())
        print(method,scenario,len(timings),'timed groups',flush=True)
    _write(output/'timing.json',dict(rows=timings,elapsed_seconds=perf_counter()-began,**_worker_memory()))


def _score_fields(plan, output, scenario):
    from physgraph.evaluation.ritz import fem_errors
    from physgraph.experiments.pignn_holdout import assess_rows

    config = plan['config']
    rows = []
    with ZipFile(output/scenario/'ritz'/'fields.zip') as learned, ZipFile(output/scenario/'fem'/'fields.zip') as baseline:
        for i,case_row in enumerate(plan[scenario]):
            for n in config['resolutions']:
                mesh,case,_ = case_meshes(case_row,n,observation=False)
                amplitudes = config['forcing_amplitudes'] if scenario=='prepared' else [None]
                for k,amplitude in enumerate(amplitudes):
                    problem = case.problem
                    if amplitude is not None:
                        problem = replace(problem,forcing=_forcing(problem,amplitude))
                    reference = solve(mesh,problem)
                    classical = np.load(BytesIO(baseline.read(_field_key(i,n,-1,k))),allow_pickle=False)
                    np.testing.assert_allclose(classical,reference.values,rtol=1e-10,atol=1e-12)
                    fem_metrics = fem_errors(mesh,classical,reference)
                    for seed in config['seeds']:
                        field = np.load(BytesIO(learned.read(_field_key(i,n,seed,k))),allow_pickle=False)
                        if field.shape != reference.values.shape or not np.isfinite(field).all():
                            raise ValueError('invalid timed nodal field')
                        identity = case_row['identity']
                        if amplitude is not None:
                            identity = hashlib.sha256(f'{identity}:sin(x)*cos(y):{amplitude}'.encode()).hexdigest()
                        rows.append(dict(scenario=scenario,identity=identity,base_identity=case_row['identity'],
                            seed=seed,resolution=n,family=case_row['family'],boundary_mode=case_row['category'],
                            forcing_amplitude=amplitude,nodes=len(mesh.nodes),triangles=len(mesh.triangles),
                            free_dofs=len(reference.reduced.interior),**fem_errors(mesh,field,reference),
                            **{f'comparator_{key}':value for key,value in fem_metrics.items()}))
    expected = len(plan[scenario])*len(config['resolutions'])*len(config['seeds'])*len(amplitudes)
    actual = {(r['identity'],r['resolution'],r['seed']) for r in rows}
    if len(actual) != expected or len(rows) != expected:
        raise ValueError('duplicate or absent benchmark rows')
    groups = defaultdict(list)
    for row in rows:
        for name,group in (('overall','all'),('seed_resolution',f'{row["seed"]}/{row["resolution"]}'),
                           ('resolution',str(row['resolution'])),('family',row['family']),
                           ('boundary',row['boundary_mode']),
                           ('resolution_family',f'{row["resolution"]}/{row["family"]}'),
                           ('resolution_boundary',f'{row["resolution"]}/{row["boundary_mode"]}')):
            groups[name,group].append(row)
    assessed = [dict(scenario=scenario,level=level,group=group,count=len(group_rows),
                     comparator_mean_h1=float(np.mean([r['comparator_relative_fem_h1'] for r in group_rows])),
                     **assess_rows(group_rows,config['criteria'])) for (level,group),group_rows in sorted(groups.items())]
    return rows,assessed


def _timing_summary(timings, peaks, cells, levels):
    summaries = []
    for scenario in ('cold','prepared'):
        for n in (None,*levels):
            records = {}
            for method in ('ritz','fem'):
                rows = [r for r in timings if r['scenario']==scenario and r['method']==method
                        and (n is None or r['n']==n)]
                by_case = defaultdict(list)
                for row in rows:
                    by_case[row['case_index'],row['n'],row['seed']].append(row['seconds_per_rhs'])
                medians = [float(np.median(times)) for times in by_case.values()]
                times = [r['seconds_per_rhs'] for r in rows]
                stats = dict(scenario=scenario,method=method,n=n,workloads=len(by_case),runs=len(rows),
                    median_seconds_per_rhs=float(np.median(times)),p95_seconds_per_rhs=float(np.quantile(times,.95)),
                    mean_workload_median_seconds_per_rhs=float(np.mean(medians)),
                    peak_rss_bytes=peaks[scenario][method]['peak_rss_bytes'],
                    memory_source=peaks[scenario][method]['memory_source'])
                for key in ('setup_s','mesh_s','prepare_s','checkpoint_load_s','inference_s'):
                    stats[f'mean_{key}_per_rhs'] = float(np.mean([r[key]/r['rhs_count'] for r in rows]))
                records[method] = stats
            relevant = [cell for cell in cells if cell['scenario']==scenario and
                        ((n is None) or
                         (cell['level']=='seed_resolution' and cell['group'].endswith(f'/{n}'))
                         or (cell['level']=='resolution' and cell['group']==str(n))
                         or (cell['level'] in ('resolution_family','resolution_boundary')
                             and cell['group'].startswith(f'{n}/')))]
            passed = bool(relevant) and all(cell['passed'] for cell in relevant)
            ratio = (records['ritz']['mean_workload_median_seconds_per_rhs']/
                     records['fem']['mean_workload_median_seconds_per_rhs'])
            for stats in records.values():
                summaries.append(stats | dict(ritz_accuracy_passed=passed,ritz_over_fem=ratio))
    return summaries


def _host():
    info = Path('/proc/cpuinfo')
    lines = info.read_text().splitlines() if info.exists() else []
    return dict(cpu=next((line.split(':',1)[1].strip() for line in lines if line.startswith('model name')),
                         platform.processor()),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                platform=platform.platform())


def run(config_path, archive, qualification, parity, output):
    from physgraph.experiments.pignn_ritz_public import qualification_archive
    from physgraph.visualization.ritz_benchmark import accuracy_time
    began = perf_counter()
    env = environment_manifest()
    if env['git_dirty'] is not False:
        raise ValueError('benchmark requires clean committed sources')
    config_path,archive,qualification,parity,output = map(Path,(config_path,archive,qualification,parity,output))
    config = _json(config_path)
    parity_record = _json(parity)
    if (parity_record['git_dirty'] is not False or parity_record['source_sha256'] != env['source_sha256']
        or parity_record['config']['config_sha256'] != _sha(config_path)
        or parity_record['metrics']['status'] != 'PASSED'
        or len(parity_record['metrics']['rows']) != 400
        or len(parity_record['metrics']['cells']) != 20
        or not all(c['passed'] for c in parity_record['metrics']['cells'].values())):
        raise ValueError('reproduce archived development before collecting timings')
    checkpoints = qualification_archive(qualification)
    plan = _plan(config,archive,qualification,checkpoints)
    output.mkdir(parents=True)
    plan_path = output/'timing_plan.json'
    _write(plan_path,plan | dict(config_sha256=_sha(config_path),parity_manifest_sha256=_sha(parity)))
    plan_hash = _sha(plan_path)
    (output/'timing_plan.sha256').write_text(f'{plan_hash}  timing_plan.json\n')
    timings,peaks = [],{}
    worker_env = dict(os.environ)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        worker_env[name] = str(config['threads'])
    for scenario in ('cold','prepared'):
        (output/scenario).mkdir()
        peaks[scenario] = {}
        for method in ('fem','ritz'):
            result = output/scenario/method
            command = [sys.executable,str(ROOT/'scripts/benchmark_scalar_ritz.py'),'worker',
                       '--plan',str(plan_path),'--output',str(result),'--method',method,'--scenario',scenario]
            with (output/f'{scenario}_{method}.log').open('w') as log:
                subprocess.run(command,env=worker_env,stdout=log,stderr=subprocess.STDOUT,check=True)
            measured = _json(result/'timing.json')
            timings.extend(measured.pop('rows'))
            peaks[scenario][method] = measured
            print(method,scenario,'timed',flush=True)
    if _sha(plan_path) != plan_hash:
        raise RuntimeError('benchmark plan changed during timing')
    rows,cells = [],[]
    for scenario in ('cold','prepared'):
        scored,assessed = _score_fields(plan,output,scenario)
        rows.extend(scored)
        cells.extend(assessed)
    summary = _timing_summary(timings,peaks,cells,config['resolutions'])
    _csv(output/'timings.csv',timings)
    _csv(output/'timing_summary.csv',summary)
    _csv(output/'cases.csv',rows)
    flattened = []
    for cell in cells:
        values = cell['metrics']
        flattened.append({k:v for k,v in cell.items() if k!='metrics'} | dict(
            mean_l2=values['relative_fem_l2']['mean'],max_l2=values['relative_fem_l2']['max'],
            mean_h1=values['relative_fem_h1']['mean'],max_h1=values['relative_fem_h1']['max'],
            dirichlet_max=values['max_dirichlet_error']['max']))
    _csv(output/'cells.csv',flattened)
    accuracy_time(output/'accuracy_vs_time.png',summary,flattened)
    after = environment_manifest()
    if after['git_dirty'] is not False or after['source_sha256'] != env['source_sha256']:
        raise RuntimeError('source changed during benchmark')
    return write_manifest(output/'manifest.json',
        config | dict(config_sha256=_sha(config_path),timing_plan_sha256=plan_hash,
            parity_manifest_sha256=_sha(parity),hardware=_host(),checkpoint_hashes={str(s):h for s,(_,h) in checkpoints.items()},
            timing_scope='per case in resident worker after imports, OS file cache unspecified; figures and scoring outside timing',
            memory_scope='isolated worker high-water RSS including runtime, inputs and field archive writes; see per-worker source'),
        dict(status='MEASURED',case_rows=len(rows),timing_rows=len(timings),cells=cells,
             timing_summary=summary,workers=peaks,test_evaluated=False),perf_counter()-began)
