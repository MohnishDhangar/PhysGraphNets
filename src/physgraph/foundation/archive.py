"""Admit only the exact Full archive and indexed native histories."""
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np

from physgraph.teacher.labels import open_run, history_rows
from physgraph.teacher.trajectory import frame, wake_probe_map
from .records import (ARCHIVE, PARENTS, PHYSICS, PROBES, LIMITS, DT, check_dense,
                      check_steps, digest, fields_ok, integrity, read, require)

INDEX = {'F32-2p5ms':'F32-temporal/inputs/qualification','F32-1p25ms':'F32-temporal',
         'R32-1p25ms':'R32-layout'}


def extract(archive, root):
    archive = Path(archive)
    require(root.name=='native','expected a native directory')
    if archive.is_dir():
        pins = {'F32-2p5ms':'d741fdbd2d34b352eb84ec1c3356ff2028aa6ab1558d6060951f5db21104c5c1',
                'F32-1p25ms':'485d1865d2ea2599560f0d1cb466c23c23895df98703b509064ec0a85d6424f1',
                'R32-1p25ms':'136a8c181fcfdc3ecbe575b46f77d3dc6ee10ba01d5640b87d94ef23cca88136'}
        for name,folder in INDEX.items():
            index = archive/folder/'review/native-index.jsonl'
            require(digest(index)==pins[name], 'expanded input index mismatch')
            rows = index.read_text().splitlines()
            (root/name).mkdir(exist_ok=True,parents=True)
            for entry in map(json.loads,rows):
                src,dst = archive/'native'/entry['path'],root/entry['path']
                require(digest(src)==entry['sha256'], 'expanded member mismatch')
                if not dst.exists():
                    shutil.copyfile(src,dst)
                require(digest(dst)==entry['sha256'],'scratch conflict')
            require(len(list((root/name).iterdir()))==len(rows),'unexpected native files')
        return
    require(digest(archive)==ARCHIVE, 'expected the exact Full archive')
    with zipfile.ZipFile(archive) as z:
        for name, folder in INDEX.items():
            rows = z.read(folder+'/review/native-index.jsonl').splitlines()
            for r in map(json.loads,rows):
                dst = root/r['path']
                require(dst.parent==root/name, 'unexpected archive member')
                if not dst.exists():
                    z.extract('native/'+r['path'],root.parent)
                require(dst.stat().st_size==r['bytes'] and digest(dst)==r['sha256'], str(dst))
            require(len(list((root/name).iterdir()))==len(rows), 'unexpected native files')


def admit(root):
    dt = {'F32-5ms':.005,'F32-2p5ms':.0025}.get(root.name,DT)
    if root.name=='F32-5ms':
        index = root.parent/'review/native-index.jsonl'
        require(digest(index)=='45bb4a29d71c49b504a49b14f1ad154351b2f9274eaabfe3c6a697528daa7e29',
                'unverified 5 ms index')
        for entry in map(json.loads,index.read_text().splitlines()):
            require(digest(root.parent/entry['path'])==entry['sha256'],'5 ms member')
    layout = root.name[:3]
    require((root.name in INDEX or root.name=='F32-5ms') and digest(root/'mesh.msh')==PARENTS[layout], 'mesh identity')
    d,c = open_run(root)
    require(c==d.contract and d.case.dt==dt and d.case.arm=='N1' and c['physical']==PHYSICS
            and d.case.cadence==.04 and d.case.duration==8, 'effective clock or physical contract')
    rows = history_rows(root,c)
    complete = read(root/'complete.json')
    last = round(8/dt)
    require((complete['start'],complete['last'],complete['returned'],len(rows))==(0,last,200,200),
            'incomplete trajectory')
    audit = read(root/'step-audit.json')
    dense = read(root/'dense-lift.json')
    check_steps(audit,0,last,dt)
    check_dense(dense,0,last,dt,dt==DT)
    if dt==DT:
        chunks = list(map(json.loads,(root/'observations.jsonl').read_text().splitlines()))
        require([v['primary'] for v in chunks]==rows and
                [r for v in chunks for r in v['audit']]==audit and
                [r for v in chunks for r in v['dense']]==dense, 'journal mismatch')
    probe, defect = wake_probe_map(d.space)
    measurements = []
    for j,row in enumerate(rows):
        i = row['step']
        a = frame(root,i,c)
        fields_ok(d,a)
        if dt==DT:
            require(chunks[j]['step']==i and chunks[j]['seal']==digest(root/f'step-{i:05}.seal.json'),
                    'wrong observation seal')
        u,p = a['velocity'],a['pressure']
        diag = d.diag.evaluate(u,p,i*dt)
        integrity(diag)
        require(row['nonlinear_residual']==audit[i-1]['nonlinear_residual'], 'residual mismatch')
        for k,v in diag.items():
            if isinstance(v,dict):
                require(all(abs(val-row['diagnostics'][k][key])<2e-13 for key,val in v.items()),k)
            else:
                require(abs(row['diagnostics'][k]-v)<2e-13, k)
        sample = dict(step=i,time=i*dt,**diag,**d.diag.load_components(u,p),
                      **dict(zip(PROBES,probe@u[:,1],strict=True)))
        if i*dt>=5.5:
            record = dense[i-round(5.5/dt)]
            require(all(abs(sample[k]-v)<2e-13 for k,v in record.items() if k!='step'),
                    'dense and primary disagree')
        measurements.append(sample)
    info = dict(contract=c, defaults=d.case.spec['solver'], effective_dt=dt,
                mesh_sha256=digest(root/'mesh.msh'), dofs_sha256=digest(root/'dofs.npz'),
                steps=last, frames=len(rows), dense=len(dense), basis_error=defect,
                maxima={k:max(abs(r[k]) for r in measurements) for k in (*LIMITS,'outlet_reverse_flux')},
                max_nonlinear_residual=max(r['nonlinear_residual'] for r in audit),
                receipt=complete, bytes=sum(f.stat().st_size for f in root.iterdir()),
                compressed_states=sum(f.stat().st_size for f in root.glob('step-*.npz')))
    return d, measurements, dense, info
