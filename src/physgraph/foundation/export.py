"""One portable FP64 mixed-field product and an opt-in quantization diagnostic.

This product has neither microstep history nor checkpoint headers. It is never
eligible for restart. Only native admission can create it.
"""
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from physgraph.experiments.stage3b.seals import sync_directory
from physgraph.fem.flow_transfer import field_mass

from .archive import extract
from .assessment import trajectory
from .mixed import topology, pack, unpack
from .records import DT, STRIDE, STEPS, LIMITS, digest, identity, publish, read, require
from .scoring import historical, events
from .trajectory import MESHES, configuration

JOBS = ('F32','R32','F32-H1','R32-H1')
REFERENCE = 'coefficients-fp64.npy'
DERIVED = 'diagnostic-fp32.npy'
CLOCK = 'clock.npz'
GRAPH = 'graph.npz'


def admitted(job, work, spec, archive=None):
    require(job in JOBS,'unknown export job')
    if job.endswith('-H1'):
        return trajectory(job,work/job/'mesh.msh',[work/stage/job for stage in ('pilot','full')],spec)
    require(archive is not None,'parent export requires Full')
    extract(archive,work/'native')
    return historical(work/'native'/(job+'-1p25ms'))


def verify(root, *, expected_id):
    """Open only the FP64 reference using the external product identity."""
    meta = read(root/'reference.json')
    require(identity(meta)==expected_id and meta['kind']=='native-primary' and
            meta['precision']=='float64' and meta['restart'] is False,'wrong export identity')
    require(set(meta['files'])=={REFERENCE,GRAPH,CLOCK}, 'invalid export manifest')
    for key,h in meta['files'].items():
        require(digest(root/key)==h,'export digest mismatch '+key)
    steps = np.arange(STRIDE, STEPS+1, STRIDE)
    require(meta['effective_dt']==meta['contract']['configuration']['dt']==DT and
            meta['output_interval']==meta['contract']['configuration']['output_dt']==DT*STRIDE and
            meta['frames']==len(steps) and meta['mesh_sha256']==MESHES[meta['job']],
            'wrong resolved field metadata')
    with np.load(root/CLOCK,allow_pickle=False) as t:
        require(np.array_equal(t['step'],steps) and np.array_equal(t['time_s'],steps*DT),'wrong export clock')
    with np.load(root/GRAPH,allow_pickle=False) as g:
        graph = {k:g[k] for k in g.files}
    require(graph['dt']==DT and graph['output_dt']==STRIDE*DT,'graph clock mismatch')
    values = np.load(root/REFERENCE,mmap_mode='r',allow_pickle=False)
    require(values.ndim==2 and values.shape[0]==len(steps),'invalid returned field count')
    for row in values:
        unpack(graph,row)
    return graph,values


def _quantization(series,graph,values,folder,reference_id):
    """Round trip through a separate file, using the saved bytes for all diagnostics."""
    target = folder/DERIVED
    rounded = np.lib.format.open_memmap(target, mode='w+', dtype=np.float32, shape=values.shape)
    for a,b in zip(values,rounded,strict=True):
        b[:] = a
    rounded.flush()
    del rounded
    rounded = np.load(target,mmap_mode='r',allow_pickle=False)
    d = series.domain
    mass = d.diag.ops.mass_scalar,field_mass(d.space,1)
    errors = {k:[] for k in ('velocity_m_s','pressure_m2_s2','drag','lift','moment')}
    tests = {'rounded':[], 'restored_trace':[]}
    for a,b,sample in zip(values,rounded,series.samples,strict=True):
        u,p = unpack(graph,a)
        u32,p32 = unpack(graph,b.astype(np.float64))
        for key,e,m in zip(('velocity_m_s','pressure_m2_s2'),(u32-u,p32-p),mass,strict=True):
            errors[key].append(np.sum(e*(m@e))/d.quality['area'])
        metrics = d.diag.evaluate(u32,p32,sample['time'])
        for k in ('drag','lift','moment'):
            errors[k].append((sample[k]-metrics[k])**2)
        tests['rounded'].append(dict(time=sample['time'],**metrics))
        u32[d.diag.fixed] = u[d.diag.fixed]
        tests['restored_trace'].append(d.diag.evaluate(u32,p32,sample['time']))
    audit = {}
    for key,rows in tests.items():
        audit[key] = {k:dict(limit=v,maximum=max(abs(r[k]) for r in rows),
                             failed=sum(int(abs(r[k])>v) for r in rows)) for k,v in LIMITS.items()}
    timing = events(tests['rounded'][149:],series.samples[149:])
    return dict(kind='quantization-diagnostic',precision='float32',reference_id=reference_id,
                restart=False,conservation_certification=False,training_eligible=False,
                files={DERIVED:digest(target)},bytes=target.stat().st_size,integrity=audit,
                rms={k:np.sqrt(np.mean(v)) for k,v in errors.items()},
                lift_timing_ms=timing['worst_ms'],matched=timing['matched'])


def write(series, job, target, *, diagnostic_fp32=False):
    d = series.domain
    require(job in JOBS and digest(d.path)==MESHES[job],'job and input mesh conflict')
    if job.endswith('-H1'):
        require(series.info.get('run_id')==identity(configuration(d,job)) and series.info.get('tip'),
                'unresolved checkpoint provenance')
    else:
        require(series.info.get('contract')==d.contract and series.info.get('effective_dt')==DT,
                'unresolved archived clock')
    require(series.info['steps']==STEPS and series.info['frames']==len(series.samples)
            and series.info['dense']==len(series.dense)==2001,'incomplete trajectory')
    require(d.case.dt==DT and d.case.cadence==.04 and d.case.duration==8,'wrong effective clock')
    require([s['step'] for s in series.samples]==list(range(STRIDE,STEPS+1,STRIDE))
            and all(s['time']==s['step']*DT for s in series.samples),'incomplete primary clock')
    graph = topology(d)
    target.parent.mkdir(parents=True,exist_ok=True)
    require(not target.exists(),'export already exists')
    estimate = len(series.samples)*d.quality['dofs']*(12 if diagnostic_fp32 else 8)
    require(shutil.disk_usage(target.parent).free > estimate+25_010_000_000,'export disk reserve')
    with TemporaryDirectory(dir=target.parent,prefix='.export-') as tmp:
        root = Path(tmp)/'product'
        root.mkdir()
        steps = np.array([s['step'] for s in series.samples])
        np.savez_compressed(root/CLOCK,step=steps,time_s=steps*DT)
        np.savez_compressed(root/GRAPH,**graph)
        values = np.lib.format.open_memmap(root/REFERENCE, mode='w+',dtype=np.float64,
                                          shape=(len(steps),d.quality['dofs']))
        for j in range(len(steps)):
            a = series.state(j)
            values[j] = pack(graph,a['velocity'],a['pressure'])
        values.flush()
        del values
        meta = dict(schema=1,kind='native-primary',precision='float64',restart=False,
                    job=job,contract=d.contract,case_template=d.case.spec,
                    effective_dt=d.case.dt,output_interval=d.case.cadence,frames=len(steps),
                    state_layout='interleaved P2 velocity pairs then P1 pressure',
                    source_identity=series.info.get('run_id',d.contract['trajectory']),
                    source_tip=series.info.get('tip'),mesh_sha256=digest(d.path),
                    files={f:digest(root/f) for f in (GRAPH,CLOCK,REFERENCE)})
        publish(root/'reference.json',meta)
        key = identity(meta)
        saved,values = verify(root,expected_id=key)
        require(saved.keys()==graph.keys() and all(np.array_equal(v,saved[k]) for k,v in graph.items()),
                'static topology changed')
        for j,row in enumerate(values):
            a = series.state(j)
            u,p = unpack(saved,row)
            require(np.array_equal(u,a['velocity']) and np.array_equal(p,a['pressure']),'export round trip')
        receipt = dict(job=job,reference_id=key,frames=len(steps),round_trip_max_abs=0.,
                       bytes={k:(root/k).stat().st_size for k in meta['files']})
        if diagnostic_fp32:
            receipt['derived'] = _quantization(series,saved,values,root,key)
            publish(root/'derived.json',receipt['derived'])
            require(digest(root/REFERENCE)==meta['files'][REFERENCE],'reference overwritten')
        publish(root/'receipt.json',receipt)
        for f in root.iterdir():
            with f.open('rb') as stream:
                os.fsync(stream.fileno())
        sync_directory(root)
        root.rename(target)
        sync_directory(target.parent)
        return receipt


def audit(archive,work,spec,out):
    evidence = {}
    for job in JOBS:
        with TemporaryDirectory(dir=work) as tmp:
            series = admitted(job,work,spec,archive)
            receipt = write(series,job,Path(tmp)/job,diagnostic_fp32=True)
            evidence[job] = receipt
            print(job,receipt['frames'],receipt['derived']['integrity']['rounded'],flush=True)
            del series
    publish(out/'field_export_audit.json',evidence)
