"""Local resource gates for the paired H1 interventions. No background tasks."""
import sys
import uuid

from .assessment import table
from .build import revision
from .monitor import monitor
from .records import digest, publish, read, require, resources
from .resources import bytes_in, resource_row
from .selective import CONTROL_MESHES

MIN_START_KIB = 2.7*1024**2
MAX_TREE_KIB = int(1.8*1024**2)
WALL_LIMIT = 14400
PAIR_BYTES = 2_000_000_000


def jobs(arm):
    names = [k for k in CONTROL_MESHES if k.endswith('-'+arm)]
    require(len(names)==2,'unregistered intervention')
    return names


def timings(work,job,stage):
    return sorted((work/'control-logs').glob(job+'-'+stage+'-*.json'))


def audit(work,arm):
    """An estimate based on 2 real startup blocks, never an accuracy claim."""
    cost = {}
    wall = size = 0
    for job in jobs(arm):
        root = work/'pilot'/job
        require(digest(work/job/'mesh.msh')==CONTROL_MESHES[job],'control mesh mismatch')
        pilot = timings(work,job,'pilot')
        full = timings(work,job,'full')
        elapsed = sum(read(f)['wall_s'] for f in pilot+full)
        wall += elapsed
        size += bytes_in(root)+bytes_in(work/'full'/job)+bytes_in(work/job)
        if (root/'segment-00064').exists():
            row = resource_row(job,[root],pilot)
            require(row['steps']==64 and len(pilot)>0 and row['sampled_tree_peak_KiB']<=MAX_TREE_KIB,
                    'pilot peak or coverage')
            require(sum(read(f)['wall_s'] for f in pilot)<=180,'pilot time budget')
            blocks = [read(f)['block_s'] for f in root.glob('attempt-*/block-*.json')]
            require(len(blocks)==2,'missing pilot block timing')
            cost[job] = dict(best_s=200*min(blocks),expected_s=100*sum(blocks)+90,
                             conservative_s=1.5*200*max(blocks)+90,
                             expected_bytes=1.1*6400*row['bytes_per_step'])
    env = resources()
    available = env['memory_KiB']['MemAvailable']
    guards = dict(available_memory=available>=MIN_START_KIB,
                  disk=env['disk_free_bytes']>25_000_000_000+max(0,PAIR_BYTES-size),
                  remaining_time=wall<WALL_LIMIT,remaining_storage=size<PAIR_BYTES)
    if len(cost)==2:
        guards.update(forecast_time=sum(c['expected_s'] for c in cost.values())<=WALL_LIMIT,
                      forecast_storage=sum(c['expected_bytes'] for c in cost.values())<=PAIR_BYTES)
    return dict(arm=arm,environment=env,revision=revision(),pilot_estimates=cost,worker_wall_s=wall,
                stored_bytes=size,guards=guards,status='READY' if all(guards.values()) else 'BLOCKED')


def launch(work,arm,job,stage,until):
    require(job in jobs(arm),'wrong intervention')
    require(stage in ('pilot','full'),'wrong stage')
    require((stage=='pilot' and until==64) or
            (stage=='full' and until in range(96,6401,32)), 'invalid target')
    decision = audit(work,arm)
    logs = work/'control-logs'
    logs.mkdir(exist_ok=True)
    uid = uuid.uuid4().hex
    publish(logs/('preflight-'+uid+'.json'),dict(**decision,job=job,until=until))
    require(decision['status']=='READY','resource gate '+str(decision['guards']))
    if stage=='full':
        require(len(decision['pilot_estimates'])==2,'need both 64-step pilots')
    used = sum(read(p)['wall_s'] for p in timings(work,job,'pilot'))
    remaining = (180-used if stage=='pilot' else WALL_LIMIT-decision['worker_wall_s'])
    require(remaining>40,'insufficient time for another block')
    target = work/stage/job
    cmd = [sys.executable,'-u','-m','physgraph.foundation.run',job,str(work/job/'mesh.msh'),
           str(target),'--until',str(until),'--seconds',str(int(remaining))]
    if stage=='full':
        cmd += ['--prior',str(work/'pilot'/job)]
    monitor(logs/(job+'-'+stage+'-'+uid+'.log'),cmd,
            max_tree_kib=MAX_TREE_KIB,max_wall_s=remaining)


def measured(work,arm,out,completed=False):
    rows = []
    for job in jobs(arm):
        roots = [work/'pilot'/job]
        timed = timings(work,job,'pilot')
        if completed:
            roots.append(work/'full'/job)
            timed += timings(work,job,'full')
        row = resource_row(job,roots,timed)
        require(row['steps']==(6400 if completed else 64),'incomplete measurements')
        rows.append(row)
    table(out/(('production-' if completed else 'pilot-')+arm+'.csv'),rows)
    publish(out/(('cost-' if completed else 'budget-')+arm+'.json'),audit(work,arm))
