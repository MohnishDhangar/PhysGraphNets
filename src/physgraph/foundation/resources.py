"""Account for measured startup, restart, solver and storage separately."""

import numpy as np

from .assessment import table
from .records import identity, read, require


def bytes_in(root):
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())


def resource_row(job,roots,tree_samples):
    segments = sorted([s for p in roots for s in p.glob('segment-*')],key=lambda p:p.name)
    blocks = [read(f) for p in roots for f in p.glob('attempt-*/block-*.json')]
    ends = [read(f) for p in roots for f in p.glob('attempt-*/end.json')]
    starts = [read(f) for p in roots for f in p.glob('attempt-*/start.json')]
    obs = [read(s/'observations.json') for s in segments]
    steps = [step for o in obs for step in o['steps']]
    require([s['step'] for s in steps]==list(range(1,len(steps)+1)),'noncontiguous cost record')
    covered = sum(b['block_s'] for b in blocks)
    sizes = {k:sum((s/k).stat().st_size for s in segments) for k in ('field.npz','older.npz')}
    duration = [r['step_s'] for r in steps]
    complete = len(ends)==len(starts)
    cfg = read(roots[0]/'resolved.json')
    return dict(job=job,run_id=identity(cfg),steps=len(steps),attempts=len(starts),
        interrupted=len(starts)-len(ends),measured_blocks_s=covered,
        domain_s_recorded=sum(e['domain_s'] for e in ends),
        initialize_s_recorded=sum(e['init_s'] for e in ends),
        validation_s_recorded=sum(e['validation_s'] for e in ends),
        restart_s_recorded=sum(e['restart_s'] for e in ends),
        wall_s_recorded=sum(e['wall_s']+e['domain_s'] for e in ends) if complete else None,
        cpu_percent=100*sum(e['cpu_s'] for e in ends)/sum(e['wall_s'] for e in ends) if ends else None,
        assembly_s=sum(s['assembly_s'] for s in steps),pc_setup_s=sum(s['pc_setup_s'] for s in steps),
        solve_s=sum(s['solve_s'] for s in steps),integrator_s=sum(duration),
        diagnostics_s=sum(o['diagnostic_s'] for o in obs),checkpoint_s=sum(b['checkpoint_s'] for b in blocks),
        refreshes=sum(int(s['refresh']) for s in steps),
        accepted_per_block_s=len(steps)/covered,p50_s=np.median(duration),p95_s=np.percentile(duration,95),
        slowest_s=max(duration),peak_KiB=max(b['peak_KiB'] for b in blocks),
        sampled_tree_peak_KiB=max((read(p)['process_tree_peak_KiB'] for p in tree_samples),default=None),
        max_nonlinear=max(s['nonlinear_residual'] for s in steps),
        max_linear=max(s['linear_residual'] for s in steps),max_weak=max(s['weak_internal'] for s in steps),
        bytes_per_step=sum(bytes_in(s) for s in segments)/len(steps),
        field_compressed=sizes['field.npz'],history_compressed=sizes['older.npz'],
        directory_bytes=sum(bytes_in(p) for p in roots))


def report(work,out,complete):
    rows = []
    for job in ['F32-H1','R32-H1']:
        pilot = work/'pilot'/job
        rows.append(resource_row(job,[pilot],[work/(job+'-pilot.json')]))
        if complete:
            samples = [p for p in work.glob(job+'-*.json') if p.stem.split('-')[-1].isdigit()]
            rows.append(resource_row(job,[pilot,work/'full'/job],samples+[work/(job+'-pilot.json')]))
    table(out/('resource_measurements.csv' if complete else 'pilot.csv'),rows)
    return rows


