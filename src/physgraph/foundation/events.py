"""Secondary mechanisms for a verified ordered dense event pair."""
import numpy as np
from .lag import fit
from .records import PROBES


def context(a,b,hits):
    if not hits['matched']:
        return []
    signals = [{key:np.array([row[key] for row in s.dense])
                for key in ('time','lift','pressure_lift','viscous_lift',*PROBES)} for s in (a,b)]
    result = []
    for x,y in zip(hits['candidate'],hits['reference'],strict=True):
        center = y['time']
        lo,hi = center-.08,center+.08
        if lo<5.62 or hi>7.88:
            result.append(dict(time=center,status='insufficient support for lag search'))
            continue
        changes = {}
        for key in ('pressure_lift','viscous_lift','lift'):
            c,d = [np.interp(center,s['time'],s[key]) for s in signals]
            changes[key] = c-d
        shifts = {}
        for key in PROBES:
            pairs = [(s['time'],s[key]) for s in signals]
            lag,(residual,_,_) = fit(*pairs,(lo,hi),False)
            shifts[key] = dict(ms=lag*1000,rms=residual,boundary=bool(abs(lag)>=.1199999))
        result.append(dict(time=center,status='diagnostic',at_reference_root=changes,
                           local_probe_delay=shifts,window=[lo,hi],
                           linearized_ms=-1000*changes['lift']/y['slope_per_s'],
                           observed_ms=1000*(x['time']-center)))
    return result


def late_summary(a,b):
    out = {}
    for key in ('lift','pressure_lift','viscous_lift',*PROBES):
        series = [np.array([r[key] for r in s.dense if r['time']>=6.]) for s in (a,b)]
        delta = series[0]-series[1]
        out[key] = dict(bias=delta.mean(),centered_rms=np.std(delta),rms=np.sqrt(np.mean(delta**2)))
    return out
