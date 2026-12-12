"""Unshifted common-domain scores and separate event and phase diagnostics."""
import csv
import io
import zipfile
from dataclasses import dataclass
import numpy as np

from physgraph.teacher.trajectory import frame
from physgraph.experiments.stage3b.scoring import Overlay
from .archive import admit, extract, INDEX
from .lag import fit
from .records import PROBES, require, publish, resources


@dataclass
class Series:
    domain: object
    samples: list
    dense: list
    info: dict
    state: object


def historical(path):
    d, samples, dense, info = admit(path)
    return Series(d,samples,dense,info,lambda j:frame(path,samples[j]['step'],d.contract))


def roots(rows, key='lift'):
    t = np.array([r['time'] for r in rows])
    y = np.array([r[key] for r in rows])
    require(np.all(np.diff(t)>0) and np.isfinite(y).all(), 'invalid event clock or value')
    if y[0]==0 or y[-1]==0 or np.any((y[:-1]==0)&(y[1:]==0)):
        return None
    indices = np.flatnonzero(y)
    hits = []
    for i,j in zip(indices[:-1],indices[1:]):
        if y[i]*y[j]>=0:
            continue
        slope = (y[j]-y[i])/(t[j]-t[i])
        at = t[i+1] if j>i+1 else t[i]-y[i]/slope
        record = dict(time=at, direction=int(np.sign(slope)), bracket=[t[i],t[j]],
                      slope_per_s=slope, local_abs_peak=max(abs(y[t.searchsorted(at-.08):t.searchsorted(at+.08,'right')])))
        for field in ('pressure_lift','viscous_lift',*PROBES):
            if field in rows[0]:
                record[field] = np.interp(at,t,[r[field] for r in rows])
        hits.append(record)
    return hits


def events(a,b,key='lift'):
    left,right = roots(a,key),roots(b,key)
    target = [-1,1,-1,1] if key=='lift' else [r['direction'] for r in left or []]
    matched = bool(target) and all([r['direction'] for r in hits or []]==target for hits in (left,right))
    offsets = [(x['time']-y['time'])*1000 for x,y in zip(left,right,strict=True)] if matched else []
    return dict(candidate=left,reference=right,matched=matched,offset_ms=offsets,
                absolute_ms=list(map(abs,offsets)),worst_ms=max(map(abs,offsets),default=None))


def screen(value, timing=False):
    strict,loose = (3,12) if timing else (.003,.015)
    if value is None or not np.isfinite(value):
        return 'INCONCLUSIVE'
    return 'QUALIFIED_STRICT' if value<=strict else 'QUALIFIED_LOOSE' if value<=loose else 'FAILED'


def compare(a,b):
    require(a.domain.keys['physical']==b.domain.keys['physical'], 'different physical cases')
    for s in (a,b):
        require([r['time'] for r in s.samples]==[i*.04 for i in range(1,201)] or
                len(s.samples)==200 and np.allclose([r['time'] for r in s.samples],np.arange(1,201)*.04,
                                                      atol=1e-13,rtol=0), 'incomplete clock')
    overlay = Overlay(a.domain.space,b.domain.space)
    require(overlay.same_domain, 'unexpected excluded area')
    x,y = overlay.xy.T
    zones = dict(bulk=np.ones(len(x),bool),wake=(x>.28)&(x<1)&(abs(y-.2)<.1),
                 near_body=np.hypot(x-.2,y-.2)<.11)
    weights = {k:overlay.weights[m] for k,m in zones.items()}
    errors = []
    for j,(l,r) in enumerate(zip(a.samples,b.samples,strict=True)):
        u,v = a.state(j),b.state(j)
        row = {k:l[k]-r[k] for k in ('drag','lift','moment','pressure_lift','viscous_lift',
               'pressure_drag','viscous_drag','outlet_reverse_flux',*PROBES)}
        for i,k in enumerate(('velocity','pressure')):
            delta = overlay.maps[0][i]@u[k]-overlay.maps[1][i]@v[k]
            sq = np.sum(delta.reshape(len(x),-1)**2,axis=1)
            for name,m in zones.items():
                w = weights[name]
                require(w.sum()>0,'empty region')
                row[name+'.'+k] = np.sqrt(w@sq[m]/w.sum())
        errors.append(dict(time=l['time'],**row))
    rms, peaks = {},{}
    for name,slice_ in [('full',slice(None)),('startup',slice(25)),('late',slice(149,None))]:
        rms[name] = {k:np.sqrt(np.mean([r[k]**2 for r in errors[slice_]])) for k in row}
        peaks[name] = [{k:[op([(r[k],r['time']) for r in s.samples[slice_]]) for op in (min,max)]
                        for k in ('lift','drag','moment')} for s in (a,b)]
    primary = events(a.samples[149:],b.samples[149:])
    dense = events(*([r for r in s.dense if r['time']>=6.] for s in (a,b)))
    probes = {}
    for key in PROBES:
        series = [s.dense if key in s.dense[0] else s.samples for s in (a,b)]
        ts = [(np.array([v['time'] for v in rows]),np.array([v[key] for v in rows])) for rows in series]
        lag, (error,_,_) = fit(*ts,(7.,7.8),False)
        probes[key] = dict(lag_ms=lag*1000, residual_m_s=error, counts=list(map(len,series)),
                           primary=events(a.samples[149:],b.samples[149:],key))
    return dict(area=overlay.area,excluded=overlay.excluded,rms=rms,extrema=peaks,
                primary=primary,dense=dense,probes=probes,history=errors,
                peak_process_KiB=resources()['peak_KiB'])


def replay(archive,work,out):
    root = work/'native'
    extract(archive,root)
    series = {name:historical(root/name) for name in INDEX}
    results = dict(archives={name:s.info for name,s in series.items()})
    for key,name,folder in [('temporal','F32-2p5ms','F32-temporal'),('layout','R32-1p25ms','R32-layout')]:
        score = compare(series[name],series['F32-1p25ms'])
        with zipfile.ZipFile(archive) as z:
            table = csv.DictReader(io.StringIO(z.read(folder+'/review/window-metrics.csv').decode()))
            diffs = [abs(score['rms'][r['window']][r['quantity']]-float(r['rms'])) for r in table
                     if r.get('pair','2p5-1p25')=='2p5-1p25']
        require(len(diffs)>=27 and max(diffs)<1e-12,'archive RMS discrepancy')
        expected = (9.169974442581719,8.961917465470037) if key=='temporal' else (24.436401761104065,23.720427221906704)
        for clock,value in zip(('primary','dense'),expected,strict=True):
            require(abs(score[clock]['worst_ms']-value)<1e-9,'lift replay mismatch')
        score.update(checked=len(diffs),max_rms_delta=max(diffs))
        print(key,score['primary']['offset_ms'],score['dense']['offset_ms'],max(diffs),flush=True)
        results[key]=score
    publish(out/'qualification_results.json',results)
    return series,results
