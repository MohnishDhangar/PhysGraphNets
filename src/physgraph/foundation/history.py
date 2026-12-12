"""Additional saved-field checks for the 5 ms and 2.5 ms temporal control."""
import csv
from pathlib import Path
import numpy as np
from physgraph.teacher.trajectory import wake_probe_map
from .records import PROBES, publish,require
from .scoring import compare,historical


def extra(five,two,probes,out):
    coarse,fine = historical(five),historical(two)
    with probes.open() as f:
        rows = list(csv.DictReader(f))
    worst = 0.
    checked = 0
    for run in (coarse,fine):
        matrix,_ = wake_probe_map(run.domain.space)
        dt = run.domain.case.dt
        saved = {(int(r['step']),float(r['x_m'])):float(r['uy_m_s'])
                 for r in rows if float(r['dt_ms'])==1000*dt}
        for i,sample in enumerate(run.samples):
            data = run.state(i)
            for k,t in [('older',sample['step']-1),('velocity',sample['step'])]:
                vals = matrix@data[k][:,1]
                for x,v in zip((.35,.5,.7),vals,strict=True):
                    worst = max(worst,abs(v-saved[t,x]))
                    checked += 1
    require(worst<1e-12,'probe replay')
    score = compare(coarse,fine)
    score.pop('history')
    publish(out/'earlier.json',dict(probe_checks=checked,max_error=worst,score=score,archive=coarse.info))


def old_layouts(ellipse,lift,out):
    """Twenty-millisecond controls, including already corrected query fields."""
    from physgraph.teacher.labels import open_run,history_rows
    from physgraph.teacher.trajectory import frame
    from .records import integrity, digest
    from .scoring import Series
    from .overlay import integrate

    def validated(root):
        d,c = open_run(root)
        rows = history_rows(root,c)
        require(len(rows)==200 and d.case.dt==.02 and d.case.cadence==.04,'clock')
        def load(j):
            return frame(root,rows[j]['step'],c)
        loads = []
        for j,r in enumerate(rows):
            data = load(j)
            u,p = data['velocity'],data['pressure']
            require(u.dtype==p.dtype==np.float64,'precision')
            v = d.diag.evaluate(u,p,r['step']*.02)
            integrity(v)
            require(all(abs(v[k]-r['diagnostics'][k])<1e-12 for k in ('drag','lift','moment')),'load')
            loads.append([v[k] for k in ('drag','lift','moment')])
        return Series(d,rows,[],dict(contract=c,mesh=digest(root/'mesh.msh')),load),np.array(loads)
    ref,y = validated(ellipse/'F32')
    results = {'F32':ref.info}
    for root in (ellipse/'E32',lift/'wall-Q32',lift/'wall-V32'):
        s,x = validated(root)
        c = s.info['contract']
        require(c['physical']==ref.info['contract']['physical'],'physical mismatch')
        if root.name!='E32':
            require(c['kind']=='query_representation' and
                    c['source_trajectory']==ref.info['contract']['trajectory'],'query source')
        area,excluded,fields = integrate(s,ref,None)
        rms = {k:float(np.sqrt(np.mean(v*v))) for k,v in fields.items()}
        rms.update(zip(('drag','lift','moment'),np.sqrt(np.mean((x-y)**2,axis=0)),strict=True))
        results[root.name]=dict(**s.info,area=area,excluded=excluded,rms=rms)
        print(root.name,rms,flush=True)
    publish(out/'historical_transfer.json',results)
