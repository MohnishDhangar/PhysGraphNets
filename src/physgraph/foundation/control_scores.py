"""Independent assessment of a conditional pair relative to the two H1 witnesses."""
import numpy as np
from .assessment import trajectory,pair_score,table,summary
from .budget import jobs
from .build import launcher
from .records import read,require,publish,digest
from .report import alignment,event_rows
from .secondary import wall


def evaluate(work,arm,spec,baseline,out):
    old = read(baseline/'verified.json')
    require(digest(baseline/'verified.json')=='bb79637aef353808ca963e18065c90c3c52d4409582216e2bdb71e5a49fe0467'
            and digest(baseline/'refined.json')=='7642457d16dd9b6826fe296f61eccf7b365410d2e0ae5d8672b71eef77b89e05',
            'expected the verified H1 baseline')
    f,r = jobs(arm)
    pairs = dict(layout=('R32-H1','F32-H1'),F=(f,'F32-H1'),R=(r,'R32-H1'),refined=(r,f))
    scores = {'layout':read(baseline/'refined.json')}
    verification = {}
    for key in ('F','R','refined'):
        a,b = pairs[key]
        print('Scoring', a,b,flush=True)
        def load(job):
            s = trajectory(job,work/job/'mesh.msh',[work/root/job for root in ('pilot','full')],spec)
            if job in old:
                require(s.info==old[job],'wrong H1 source history')
            if job in verification:
                require(s.info==verification[job],'chain changed during scoring')
            verification[job] = s.info
            return s
        left,right = load(a),load(b)
        cells = None
        if key!='refined':
            with np.load(work/a/'inheritance.npz',allow_pickle=False) as maps:
                cells = maps['parent_cell']
        divisions = 64 if arm=='W' else 128
        scores[key] = pair_score(left,right,wall(left,divisions),wall(right,divisions),
                                 work,nested=cells is not None,owner=cells)
        publish(out/(key+'.json'),scores[key])
        del left,right
    publish(out/'verified.json',verification)
    summary(scores,out,scope=arm+' local intervention only at 1.25 ms')
    table(out/'correction_alignment.csv',list(alignment(scores)))
    rows = [row for key,score in scores.items() for row in event_rows(key,score)]
    if rows:
        table(out/'lift_events.csv',rows)
    publish(out/'control.json',dict(arm=arm,pairs=pairs,layout_source='refined.json at 90d2af7',
            layout_digest=digest(baseline/'refined.json'),code=launcher(),dt_s=.00125,
            source_mesh={job:digest(work/job/'mesh.msh') for job in verification},
            receipt={job:verification[job]['tip'] for job in verification}))
