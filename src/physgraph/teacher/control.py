"""Recompute signed phase diagnostics from the two pinned scalar returns."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from physgraph.evaluation.flow_wake_lift import crossings
from physgraph.experiments.stage3b.seals import digest,publish


def control(original,r1,closeout,output):
    with ZipFile(closeout) as z:
        if digest(closeout)!='d3cec34212e7178e9edf53047e1b532b5adc6814eeccdc9472786c38bb0ead10':
            raise ValueError('wrong closeout')
        sources=json.loads(z.read('cylinder/matched_sources.json'))
        r1mesh=json.loads(z.read('receipts/control_check.json'))['r1_mesh']
    if digest(original)!=sources['original_zip'] or digest(r1)!=sources['r1_review_zip']:
        raise ValueError('wrong matched scalar return')
    with ZipFile(original) as z:
        rows=[]
        for name in sorted(n for n in z.namelist() if n.endswith('/COMPLETE.json')):
            seal=json.loads(z.read(name))
            member='request/postprocess.json'
            data=z.read(str(Path(name).parent/member))
            if hashlib.sha256(data).hexdigest()!=seal['files'][member]['sha256']:
                raise ValueError('invalid original history')
            rows.extend(json.loads(data)['rows'])
    with ZipFile(r1) as z:
        name,=[n for n in z.namelist() if n.endswith('-summary.json') and
               json.loads(z.read(n))['contract']['mesh_sha256']==r1mesh]
        other=list(csv.DictReader(io.StringIO(z.read(name.replace('-summary.json','-observables.csv')).decode())))
    t=np.arange(1,1601)*.005
    series=[]
    for h in (rows,other):
        if not np.array_equal(t,[float(v['time']) for v in h]):
            raise ValueError('scalar clocks differ')
        series.append(np.array([float(v['lift']) for v in h]))
    answer={}
    for window,mask in [('full',t>0),('late',t>=6)]:
        u,v=(s[mask] for s in series)
        answer[window]=dict(count=len(u),first_s=t[mask][0],last_s=t[mask][-1],
            unshifted_pct=100*np.sqrt(np.mean((u-v)**2))/.47748781595,
            original_range=[u.min(),u.max()],r1_range=[v.min(),v.max()])
    a,b=(crossings(t[t>=6],s[t>=6]) for s in series)
    if [r['direction'] for r in a]!=[r['direction'] for r in b] or len(a)!=5:
        raise ValueError('unmatched cylinder wake events')
    answer['crossings']=[dict(original=x,r1=y,r1_minus_original_s=y['time']-x['time'])
                         for x,y in zip(a,b,strict=True)]
    publish(output,answer)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('original','r1','closeout','output'): p.add_argument(name,type=Path)
    a=p.parse_args()
    control(a.original,a.r1,a.closeout,a.output)
