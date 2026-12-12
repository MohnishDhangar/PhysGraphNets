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
