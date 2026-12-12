"""Crash-safe 32-step commits on N1 refresh boundaries, single CPU worker."""
import os
from pathlib import Path
from time import perf_counter, process_time
import tempfile
import uuid

import numpy as np
from physgraph.experiments.stage3b.seals import sync_directory
from physgraph.fem.nonlinear_wake import PreparedWakeStep
from physgraph.io.flow_archive import _load, _save
from physgraph.teacher.case import Channel
from physgraph.teacher.trajectory import Domain, wake_probe_map
from .meshes import HalfSegments
from .records import (DT, STEPS, STRIDE, PHYSICS, PROBES, PARENTS, check_steps,
                      check_dense, digest, fields_ok, identity, integrity, publish,
                      read, require, resources, runtime)

MESHES = dict(PARENTS, **{
    'F32-H1':'06c187e5de53a0590b42c79cedad2ec0e626eb301a935af2ec4e09c815e54322',
    'R32-H1':'0a57ae4be80dfd856387fdda69278834c9d4d18ebea542c71e9c737220207545'})
BASE = Path(__file__).resolve().parents[1]


def resolve(job,path,spec):
    require(job in MESHES and digest(path)==MESHES[job], 'selected job and mesh conflict')
    case = (HalfSegments if job.endswith('-H1') else Channel)(spec,dt=DT)
    require(case.physical_id==PHYSICS and case.arm=='N1' and case.cadence==.04 and
            case.duration==8 and case.spec['geometry']['facets']==32,'invalid ellipse configuration')
    return Domain(case,path)


def configuration(d,job):
    files = [p for part in ('fem','teacher','core','mesh','io','physics') for p in (BASE/part).glob('*.py')]
    files += [BASE/k for k in ('experiments/stage3a_airfoil.py','experiments/stage3b/scoring.py',
              'experiments/stage3b/seals.py','experiments/flow_reference.py',
              'foundation/trajectory.py','foundation/meshes.py','foundation/records.py')]
    return dict(schema=2,job=job,mesh_sha256=digest(d.path),contract=d.contract,
                defaults=d.case.spec['solver'],physics=d.case.spec['physics'],roles=d.case.spec['roles'],
                geometry=d.case.spec['geometry'],scales=d.case.spec['loads'],units=d.case.spec['units'],
                seed=613 if job.startswith('F') else 8317,parent_run=None,start=0,end=8,
                expected_steps=STEPS,field_interval=.04,diagnostic_interval=.04,
                dense_from=5.5,dense_interval=DT,audit_interval=DT,precision='float64',
                gmres=dict(side='right',pc='MUMPS',restart=45,rtol=1e-10,atol=1e-14,max_it=150,
                           residual_bound='1.1e-14 + 2e-10 * rhs_norm',retry=1),
                nonlinear=dict(corrections=1,armijo=1e-4,halvings=12,internal_continuity=.02),
                source_base='2ed96646b8368691fa0c6854c8cc6af965ff3f52',
                source={str(p.relative_to(BASE)):digest(p) for p in files},
                environment=runtime(),threads=1)


def checkpoint(d,folder,run_id,end,parent):
    m = read(folder/'segment.json')
    files = {key:digest(folder/key) for key in ('field.npz','older.npz','observations.json')}
    require(m==header(run_id,end,parent,files),'checkpoint identity, chain or digest')
    obs = read(folder/'observations.json')
    check_steps(obs['steps'],end-STRIDE,end,DT)
    check_dense(obs['dense'],end-STRIDE,end,DT)
    data = state(folder,end)
    fields_ok(d,data)
    metrics = d.diag.evaluate(data['velocity'],data['pressure'],end*DT)
    integrity(metrics)
    require(obs['sample']['step']==end and obs['sample']['time']==end*DT,'diagnostics cursor')
    for k,v in metrics.items():
        if not isinstance(v,dict):
            require(abs(v-obs['sample'][k])<2e-13,'diagnostics mismatch '+k)
    require(d.diag.trace.evaluate(data['older'],(end-1)*DT)['trace']<=1e-12,'older trace')
    return obs


def header(run_id,end,parent,files):
    return dict(schema=1,run_id=run_id,parent=parent,first=end-STRIDE+1,last=end,
                cursor=end,dt=DT,previous_dt=DT,time=end*DT,previous_time=(end-1)*DT,
                next='BDF2',refresh_next=True,files=files,status='CHECKPOINTED')


def state(folder,i):
    data = _load(folder/'field.npz')
    old = _load(folder/'older.npz')
    require(data['time']==i*DT and data['step']==i and data['dt']==DT and
            old['time']==(i-1)*DT and old['step']==i-1,'wrong history clock')
    return dict(velocity=data['velocity'],pressure=data['pressure'],older=old['velocity'])


def chain(d,config,roots,*,complete=False):
    run_id = identity(config)
    paths = []
    for root in roots:
        require(read(root/'resolved.json')==config,'incompatible resolved run')
        paths.extend(root.glob('segment-*'))
    paths.sort(key=lambda p:p.name)
    parent = None
    samples,dense = [],[]
    for j,path in enumerate(paths,1):
        end = STRIDE*j
        require(end<=STEPS and path.name==f'segment-{end:05}', 'gap, duplicate or conflicting segment')
        obs = checkpoint(d,path,run_id,end,parent)
        samples.append(obs['sample'])
        dense.extend(obs['dense'])
        parent = digest(path/'segment.json')
    if complete:
        require(len(samples)==200 and len(dense)==2001,'incomplete trajectory')
        require(any((p/'complete.json').is_file() and read(p/'complete.json')==
                    completion(run_id,parent) for p in roots),'missing completion seal')
    return paths,parent,samples,dense


def completion(run_id,parent):
    return dict(status='COMPLETE',run_id=run_id,step=STEPS,time=8.,frames=200,dense=2001,tip=parent)


def commit(d,root,run_id,end,parent,u,p,old,obs):
    pending = Path(tempfile.mkdtemp(dir=root,prefix='.pending-'))
    _save(pending/'field.npz',velocity=u,pressure=p,step=end,time=end*DT,dt=DT)
    _save(pending/'older.npz',velocity=old,time=(end-1)*DT,step=end-1)
    publish(pending/'observations.json',obs)
    files = {f.name:digest(f) for f in pending.iterdir()}
    publish(pending/'segment.json',header(run_id,end,parent,files))
    checkpoint(d,pending,run_id,end,parent)
    final = root/f'segment-{end:05}'
    pending.rename(final)
    sync_directory(root)
    return digest(final/'segment.json'),sum(f.stat().st_size for f in final.iterdir())


def step_block(d,solver,probe,end):
    audit,dense = [],[]
    diagnostic = 0.
    for i in range(end-STRIDE+1,end+1):
        r = solver.step(refresh_preconditioner=(i-1)%4==0)
        linear = r['linear']
        audit.append(dict(step=r['step'],time=r['time'],status=r['status'],
            nonlinear_residual=r['nonlinear_residual'],weak_internal=r['weak_divergence'],
            linear_status=[l['status'] for l in linear],linear_residual=linear[-1]['residual'],
            refresh=any(l['preconditioner_switch'] for l in linear),step_s=r['integrator_s'],
            **{k:sum(l.get(k,0.) for l in linear) for k in ('assembly_s','pc_setup_s','solve_s')}))
        if i==end or i*DT>=5.5:
            tick = perf_counter()
            u,p = solver.fields()
            parts = d.diag.load_components(u,p)
            values = dict(time=i*DT,step=i,**parts,**dict(zip(PROBES,probe@u[:,1],strict=True)))
            if i*DT>=5.5:
                dense.append(dict(**values,lift=parts['pressure_lift']+parts['viscous_lift']))
            if i==end:
                sample = dict(**values,**d.diag.evaluate(u,p,i*DT))
                integrity(sample)
            diagnostic += perf_counter()-tick
    old = solver.layout.older.x.array.reshape(-1,2)[solver.layout.velocity_to_canonical]
    return u,p,old,dict(steps=audit,dense=dense,sample=sample,diagnostic_s=diagnostic)


def execute(d,job,root,*,prior=(),until=STEPS,seconds=3600,setup=0.):
    """Attach disjoint immutable prefixes. Elapsed budget includes validation."""
    start,cpu = perf_counter(),process_time()
    require(until in range(STRIDE,STEPS+1,STRIDE) and seconds>0,'invalid stop')
    config = configuration(d,job)
    run_id = identity(config)
    root.mkdir(exist_ok=True,parents=True)
    if not (root/'resolved.json').exists():
        publish(root/'resolved.json',config)
    attempt = root/('attempt-'+uuid.uuid4().hex)
    attempt.mkdir()
    env = resources()
    print(job,config['mesh_sha256'],run_id,STEPS,flush=True)
    publish(attempt/'prepared.json',dict(status='PREPARED',environment=env,run_id=run_id))
    status = 'INVALID'
    try:
        paths,parent,_,_ = chain(d,config,[*prior,root])
        first = len(paths)*STRIDE
        require(first<=until,'stop precedes checkpoint')
        status = 'BLOCKED'
        require(all(v=='1' for v in env['threading'].values()),'set all five thread counts to one')
        from petsc4py import PETSc
        require(PETSc.COMM_WORLD.size==1 and PETSc.ScalarType==np.float64 and
                PETSc.Sys.hasExternalPackage('mumps'),'single-rank real FP64 MUMPS required')
        status = 'FAILED'
        publish(attempt/'start.json',dict(status='RUNNING',start=first,parent=parent))
        ready = perf_counter()
        solver = PreparedWakeStep(d.mesh,d.case,DT,'N1')
        probe,_ = wake_probe_map(d.space)
        init = perf_counter()-ready
        tick = perf_counter()
        if first:
            data = state(paths[-1],first)
            solver.load_timed_history(first*DT,data['velocity'],(first-1)*DT,data['older'],
                                      data['pressure'],pressure_datum='natural')
        restart = perf_counter()-tick
        end = first
        block_cost = 0.
        while end<until and perf_counter()-start+block_cost < seconds*.8:
            tick = perf_counter()
            target = end+STRIDE
            u,p,old,obs = step_block(d,solver,probe,target)
            write = perf_counter()
            parent,size = commit(d,root,run_id,target,parent,u,p,old,obs)
            write = perf_counter()-write
            end = target
            elapsed = perf_counter()-tick
            block_cost = max(block_cost,elapsed*1.25)
            progress = dict(step=end,checkpoint_s=write,bytes=size,block_s=elapsed,
                            eta_s=(STEPS-end)*elapsed/STRIDE,peak_KiB=resources()['peak_KiB'])
            publish(attempt/f'block-{end:05}.json',progress)
            print(progress,flush=True)
        status = 'VERSION_COMPLETE'
        if end==STEPS:
            chain(d,config,[*prior,root])
            if not (root/'complete.json').exists():
                publish(root/'complete.json',completion(run_id,parent))
            chain(d,config,[*prior,root],complete=True)
            status = 'COMPLETE'
        receipt = dict(status=status,start=first,last=end,tip=parent,domain_s=setup,init_s=init,
                       validation_s=ready-start,restart_s=restart,wall_s=perf_counter()-start,
                       cpu_s=process_time()-cpu,peak_KiB=resources()['peak_KiB'])
        publish(attempt/'end.json',receipt)
        return receipt
    except Exception as exc:
        publish(attempt/'failure.json',dict(status=status,error=type(exc).__name__))
        raise
