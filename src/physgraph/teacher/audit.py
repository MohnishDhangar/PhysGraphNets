"""Replay sealed histories and quantify substituting labels into the next step."""
import argparse
from pathlib import Path
import numpy as np
from physgraph.experiments.stage3b.seals import read,publish
from physgraph.fem.nonlinear_wake import PreparedWakeStep
from .labels import open_run
from .trajectory import frame,install


def resume_check(original,resumed):
    _,ac=open_run(original)
    _,bc=open_run(resumed)
    if ac!=bc: raise ValueError('restart and target differ')
    worst=dict(velocity=0.,older=0.,pressure=0.)
    for row in read(resumed/'history.json'):
        i=row['step']
        x,y=frame(original,i,ac),frame(resumed,i,bc)
        for k in worst:
            worst[k]=max(worst[k],float(np.max(abs(x[k]-y[k]))))
    if max(worst.values())>1e-9: raise ValueError('continuation exceeds 1e-9 absolute')
    return worst


def substitution(evolved,labels,i):
    d,c=open_run(evolved)
    _,lc=open_run(labels)
    if lc['kind']!='query_representation' or c['mesh']!=lc['mesh']:
        raise ValueError('need matched native and represented query fields')
    solver=PreparedWakeStep(d.mesh,d.case,d.case.dt,d.case.arm)
    install(solver,evolved,i,c)
    solver.step()
    native=solver.fields()
    try:
        install(solver,labels,i,lc)
    except ValueError as error:
        refusal=str(error)
    else:
        raise AssertionError('label unexpectedly admitted for native restart')
    # Deliberate counterfactual through the numerical array API, outside the
    # restart contract. Both supplied velocities satisfy their prescribed traces.
    label=frame(labels,i,lc)
    solver.load_timed_history(float(label['time']),label['velocity'],float(label['older_time']),
                              label['older'],label['pressure'],pressure_datum='natural')
    solver.step()
    changes=[float(np.max(abs(x-y))) for x,y in zip(native,solver.fields(),strict=True)]
    return dict(step=i+1,rejection=refusal,counterfactual_max_abs=dict(zip(('velocity','pressure'),changes)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    a=p.parse_args().root
    publish(a/'restart-audit.json',dict(ellipse=resume_check(a/'C',a/'resume'),
        challenge=resume_check(a/'challenge/D',a/'challenge/resume'),
        substituted_query=substitution(a/'A',a/'C-to-A',300)))
