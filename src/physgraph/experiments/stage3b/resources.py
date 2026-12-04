"""Notebook resource admission and bounded CPU subprocess groups."""
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import time

from .seals import publish

GIB = 2**30


def contents(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, PermissionError):
        return ''


def memory_fields(path):
    return {line.split(':')[0]: int(line.split()[1])*1024
            for line in contents(path).splitlines() if line.endswith(' kB')}


def cgroups():
    memberships = [line.split(':',2) for line in contents('/proc/self/cgroup').splitlines()]
    rows = {}
    for line in contents('/proc/self/mountinfo').splitlines():
        pre, post = line.split(' - ',1)
        kind,_,options = post.split()[:3]
        if kind not in ('cgroup','cgroup2'):
            continue
        mountroot,mount = (Path(v.replace(r'\040',' ')) for v in pre.split()[3:5])
        for _, controllers, group in memberships:
            if kind == 'cgroup2' and controllers or kind == 'cgroup' and not (
                    set(controllers.split(',')) & set(options.split(',')) & {'cpu','memory','cpuset'}):
                continue
            group = Path(group)
            current = mount/group.relative_to(mountroot) if group.is_relative_to(mountroot) else mount/group.relative_to('/')
            for path in (current,*current.parents):
                if not path.is_relative_to(mount):
                    break
                keys = ('cpu.max','cpu.cfs_quota_us','cpu.cfs_period_us','cpuset.cpus.effective',
                        'memory.max','memory.high','memory.current','memory.peak','memory.stat',
                        'memory.limit_in_bytes','memory.usage_in_bytes','memory.max_usage_in_bytes')
                vals = {key:v for key in keys if (v:=contents(path/key))}
                if vals:
                    rows[str(path)] = vals
    return rows


def inspect(root, *, deadline, output_limit):
    rows = cgroups()
    memory = memory_fields('/proc/meminfo')
    ram = [memory['MemAvailable']]
    quota = []
    for vals in rows.values():
        if 'cpu.max' in vals:
            q,p = vals['cpu.max'].split()
            if q != 'max':
                quota.append(int(q)/int(p))
        if int(vals.get('cpu.cfs_quota_us',-1)) > 0:
            quota.append(int(vals['cpu.cfs_quota_us'])/int(vals['cpu.cfs_period_us']))
        for limit,current in [('memory.max','memory.current'),('memory.high','memory.current'),
                              ('memory.limit_in_bytes','memory.usage_in_bytes')]:
            limit=vals.get(limit,'max')
            if limit != 'max' and current in vals:
                ram.append(int(limit)-int(vals[current]))
    affinity = sorted(os.sched_getaffinity(0))
    cores = {}
    for cpu in affinity:
        topology = f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list'
        cores.setdefault(contents(topology) or str(cpu),cpu)
    quota = min(quota,default=float(len(affinity)))
    fs = shutil.disk_usage(root)
    return dict(affinity=affinity, physical_cpus=list(cores.values()), quota=quota,
                cpu_model=next((line.split(':',1)[1].strip() for line in contents('/proc/cpuinfo').splitlines()
                                if line.startswith('model name')),None),
                cgroup_membership=contents('/proc/self/cgroup'), cgroups=rows, host_memory=memory,
                effective_ram_bytes=max(0,min(ram)), scratch_free_bytes=fs.free,
                scratch_total_bytes=fs.total, deadline_epoch=deadline, saved_output_bytes=output_limit)


def tree_bytes(root):
    total = 0
    for path in root.rglob('*'):
        try:
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


def memory_tree(pid, seen):
    if pid in seen:
        return 0
    seen.add(pid)
    proc = Path('/proc')/str(pid)
    fields = memory_fields(proc/'smaps_rollup')
    own = fields.get('Pss',memory_fields(proc/'status').get('VmRSS',0))
    children = {int(v) for task in proc.glob('task/*/children') for v in contents(task).split()}
    return own + sum(memory_tree(child,seen) for child in children)


def run(jobs, output, root, limits):
    """Run bounded workers and seal a receipt even on refusal or interruption."""
    output.mkdir(parents=True)
    initial = inspect(root, deadline=limits['deadline'], output_limit=limits['output'])
    slots = [cpu for cpus,_,_ in jobs for cpu in cpus]
    used = tree_bytes(root)
    reason = None
    if not slots or len(slots)!=len(set(slots)) or not set(slots)<=set(initial['physical_cpus']) or len(slots)>initial['quota']:
        reason='cpu_quota_or_affinity'
    elif time.time()+limits['wall']+limits['export'] > limits['deadline']:
        reason='session_deadline'
    elif initial['effective_ram_bytes'] < limits['ram']+limits['reserve']:
        reason='ram_admission'
    elif min(initial['scratch_free_bytes']-GIB, limits['output']-used) < limits['bytes']:
        reason='disk_admission'
    started = time.monotonic()
    cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    processes, logs, peak = [], [], 0
    failure = None
    try:
        if reason is None:
            for index,(cpus,argv,environment) in enumerate(jobs):
                log= (output/f'worker-{index}.log').open('wb')
                logs.append(log)
                env=os.environ | dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS=str(len(cpus)),
                                     MKL_NUM_THREADS='1', UCX_TLS='self',
                                     OMPI_MCA_btl='self', MPLBACKEND='Agg') | environment
                processes.append(subprocess.Popen(['taskset','-c',','.join(map(str,cpus)),*map(str,argv)],
                                     env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
            import json
            with (output/'telemetry.jsonl').open('w',buffering=1) as ledger:
                while any(p.poll() is None for p in processes):
                    seen=set()
                    private=sum(memory_tree(p.pid,seen) for p in processes if p.poll() is None)
                    peak=max(peak,private)
                    snap=inspect(root,deadline=limits['deadline'],output_limit=limits['output'])
                    size=tree_bytes(root)
                    elapsed=time.monotonic()-started
                    ledger.write(json.dumps(dict(elapsed_s=elapsed, aggregate_pss_or_rss_bytes=private,
                        effective_ram_bytes=snap['effective_ram_bytes'], cgroups=snap['cgroups'],
                        output_bytes=size, scratch_free_bytes=snap['scratch_free_bytes']))+'\n')
                    if private>limits['ram'] or snap['effective_ram_bytes']<limits['reserve']:
                        reason='memory_limit'
                    elif size>min(used+limits['bytes'],limits['output']) or snap['scratch_free_bytes']<GIB:
                        reason='output_limit'
                    elif elapsed>limits['wall'] or time.time()+limits['export']>=limits['deadline']:
                        reason='wall_limit'
                    if reason:
                        break
                    time.sleep(.25)
    except BaseException as exc:
        reason=type(exc).__name__
        failure=exc
    finally:
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
        for log in logs:
            log.close()
        end=resource.getrusage(resource.RUSAGE_CHILDREN)
        wall=time.monotonic()-started
        exits=[p.returncode for p in processes]
        status='refused' if not exits else 'failed' if reason or any(exits) else 'complete'
        receipt=dict(status=status, reason=reason, exits=exits, limits=limits, wall_s=wall,
                     cpu_s=end.ru_utime+end.ru_stime-cpu.ru_utime-cpu.ru_stime,
                     provisioned_cpu_s=len(slots)*wall, peak_sampled_pss_or_rss_bytes=peak,
                     output_bytes_added=tree_bytes(root)-used, resources=initial)
        publish(output/'receipt.json',receipt)
    if failure:
        raise failure
    return receipt
