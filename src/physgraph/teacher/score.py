"""Unshifted qualification metrics on identical physical clocks and FE overlays."""
import argparse
import csv
from pathlib import Path
import numpy as np
from physgraph.evaluation.flow_wake_lift import crossings
from physgraph.experiments.stage3b.seals import read,publish
from .labels import open_run,common_region,history_rows
from .trajectory import frame


def table(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def scores(left,right,out,comparison,*,extended=False):
    left,right,out=map(Path,(left,right,out))
    a,ac=open_run(left)
    b,bc=open_run(right)
    if ac['physical']!=bc['physical'] or bc['kind']!='evolved':
        raise ValueError('different physical case or comparator is not evolved')
    if ac['kind']=='query_representation' and ac['source_trajectory']!=bc['trajectory']:
        raise ValueError('reference trajectory differs from label source')
    overlay,region=common_region(a,b)
    x,y=overlay.xy.T
    regions=dict(bulk=np.ones(len(x),bool),wake=(x>.28)&(x<1)&(abs(y-.2)<.1),
                 near_body=np.linalg.norm(overlay.xy-a.case.center,axis=1)<.11)
    def clock(root,contract):
        dt=contract['configuration']['dt']
        return {round(r['step']*dt*1e9):r for r in history_rows(root,contract)}
    l,r=clock(left,ac),clock(right,bc)
    if l.keys()!=r.keys() or not l:
        raise ValueError('scoring requires identical nonempty returned times')
    out.mkdir(parents=True,exist_ok=False)
    publish(out/'region.json',region)
    raw='raw' in next(iter(l.values()))
    rows=[]
    signed=[]
    wall_map=None
    if extended and region['identical_tagged_polygon']:
        from scipy.spatial import cKDTree
        distance,wall_map=cKDTree(b.diag.wall_xy.reshape(-1,2)).query(a.diag.wall_xy.reshape(-1,2))
        if distance.max()>1e-12:
            raise ValueError('wall quadrature mismatch')
    for ns in sorted(l):
        t=ns/1e9
        src=frame(left,l[ns]['step'],ac)
        dst=frame(right,r[ns]['step'],bc)
        row=dict(time=t)
        if extended:
            signed_row=dict(time=t)
            ref_diag=r[ns]['diagnostics']
            ref_extra=b.diag.load_components(dst['velocity'],dst['pressure'])
            verify_parts(ref_diag,ref_extra)
            wall_ref=b.diag.wall_gradient(dst['velocity']).reshape(-1,2)
            signed_row.update({f'reference.{k}':v for k,v in (ref_diag|ref_extra).items()
                               if isinstance(v,(int,float))})
        for mode in (['corrected','raw'] if raw else ['evolved']):
            diag=l[ns]['raw' if mode=='raw' else 'diagnostics']
            for k in ('drag','lift','moment'):
                row[f'{mode}.{k}']=diag[k]-r[ns]['diagnostics'][k]
            if extended:
                u=src['raw_velocity' if mode=='raw' else 'velocity']
                extra=a.diag.load_components(u,src['pressure'])
                verify_parts(diag,extra)
                signed_row.update({f'{mode}.{k}':v for k,v in (diag|extra).items()
                                   if isinstance(v,(int,float))})
                row.update({f'{mode}.{k}':v-ref_extra[k] for k,v in extra.items()})
                if wall_map is not None:
                    delta=a.diag.wall_gradient(u).reshape(-1,2)-wall_ref[wall_map]
                    row[f'{mode}.wall_normal_gradient']=np.sqrt(
                        a.diag.w.ravel()@np.sum(delta**2,axis=1)/a.diag.w.sum())
            for index,field in enumerate(('velocity','pressure')):
                name='raw_velocity' if mode=='raw' and index==0 else field
                delta=overlay.maps[0][index]@src[name]-overlay.maps[1][index]@dst[field]
                sq=np.sum(delta.reshape(len(x),-1)**2,axis=1)
                for zone,mask in regions.items():
                    weights=overlay.weights[mask]
                    if weights.sum()==0: raise ValueError('empty requested comparison region')
                    row[f'{mode}.{zone}.{field}']=np.sqrt(weights@sq[mask]/weights.sum())
        rows.append(row)
        if extended:
            signed.append(signed_row)
    table(out/'same-time.csv',rows)
    if extended:
        table(out/'signed.csv',signed)
    summary=[]
    events={}
    for window,lo,hi in [('full',0.,8.),('startup',0.,1.),('late',6.,8.)]:
        group=[v for v in rows if lo<=v['time']<=hi]
        if not group: continue
        times=[v['time'] for v in group]
        cadence=a.case.cadence
        expected_times=np.arange(1,round(hi/cadence)+1)*cadence
        expected_times=expected_times[expected_times>=lo-1e-12]
        if len(times)!=len(expected_times) or not np.allclose(times,expected_times,atol=1e-12,rtol=0):
            window += '-partial'
        def entry(k,unit,value,strict,loose,stat,eligible=True):
            summary.append(dict(case=ac['case'],physical_id=ac['physical'],candidate=left.name,
                candidate_id=ac['trajectory'],comparator=right.name,comparator_id=bc['trajectory'],
                comparison=comparison,interval=window,first_s=times[0],last_s=times[-1],samples=len(times),
                quantity=k,statistic=stat,unit=unit,value=value,strict=strict,loose=loose,
                strict_pass=eligible and value<=strict,loose_pass=eligible and value<=loose,
                allowed_use='diagnostic comparison only',application='UNSET'))
        for k in group[0]:
            if k=='time': continue
            val=np.sqrt(np.mean([v[k]**2 for v in group]))
            unit={'pressure':'m2/s2','velocity':'m/s','wall_normal_gradient':'1/s'}.get(k.split('.')[-1],'1')
            diagnostic=extended and ('_drag' in k or '_lift' in k or 'gradient' in k)
            entry(k,unit,float(val),.01,.05,'unshifted RMS')
            if diagnostic:
                summary[-1].update(strict='',loose='',strict_pass='',loose_pass='')
        if len(times)<2: continue
        event_sets=[('', 'diagnostics')]
        if extended and raw:
            event_sets.append(('raw.', 'raw'))
        for prefix,diagnostic_key in event_sets:
            for key in (('lift','drag','moment') if extended else ('lift','drag')):
                signals=[[l[round(t*1e9)][diagnostic_key][key] for t in times],
                         [r[round(t*1e9)]['diagnostics'][key] for t in times]]
                hits=[crossings(times,signal) for signal in signals]
                # Pair by order and direction only when the two event sequences agree.
                match=bool(hits[0]) and [h['direction'] for h in hits[0]]==[h['direction'] for h in hits[1]]
                offsets=[a['time']-b['time'] for a,b in zip(*hits)] if match else []
                events[window+'.'+prefix+key]=dict(candidate=hits[0],reference=hits[1],offsets_s=offsets,
                      peak_times_s=[times[int(np.argmax(s))] for s in signals],
                      trough_times_s=[times[int(np.argmin(s))] for s in signals],
                      signed_ranges=[[min(s),max(s)] for s in signals])
                if offsets: entry(prefix+key+'.zero_offset','s',max(map(abs,offsets)),.01,.04,'max abs paired offset')
                elif hits[0] or hits[1]: entry(prefix+key+'.zero_offset','s','',.01,.04,'unmatched event sequence',False)
    publish(out/'events.json',events)
    table(out/'qualification.csv',summary)
    return summary


def verify_parts(total,parts):
    for k in ('drag','lift'):
        if not np.isclose(parts['pressure_'+k]+parts['viscous_'+k],total[k],rtol=0,atol=2e-13):
            raise ValueError('conormal load components do not reconstruct total')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('candidate','reference','output','comparison'): p.add_argument(k)
    p.add_argument('--extended',action='store_true')
    a=p.parse_args()
    scores(a.candidate,a.reference,a.output,a.comparison,extended=a.extended)
