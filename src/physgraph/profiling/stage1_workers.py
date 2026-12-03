"""Linux worker admission and complete-request accounting for bounded pilots."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import resource
from shutil import disk_usage
import signal
import subprocess
from time import perf_counter, sleep

from physgraph.experiments.flow_m4_memory_forensics import effective_available, snapshot, write


MIB = 1024**2


def _headroom(sample):
    high = [group['memory.high']-group['memory.current'] for group in sample['cgroups']['groups'].values()
            if isinstance(group.get('memory.high'), int) and isinstance(group.get('memory.current'), int)]
    return min([effective_available(sample), *high])


def _sensor(path):
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def _stored(output):
    total = 0
    for path in output.rglob('*'):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            pass  # Temporary files can be renamed between enumeration and stat.
    return total


def refuse(sample, free_disk, memory_bytes, disk_bytes, reserve_bytes):
    if _headroom(sample) < memory_bytes + reserve_bytes:
        return 'insufficient_memory_headroom'
    if free_disk < disk_bytes + 1024*MIB:
        return 'insufficient_disk_headroom'
    return None


def _tree(pid):
    sample = snapshot(pid)
    for task in Path(f'/proc/{pid}/task').glob('*/children'):
        if task.parent.name != str(pid):
            try:
                sample['direct_children'].extend(task.read_text().split())
            except (FileNotFoundError, ProcessLookupError):
                pass
    return [sample['process'], *[row for child in set(sample['direct_children']) for row in _tree(int(child))]]


def _monitor(processes, output, start, wall_s, memory_bytes, disk_bytes, reserve_bytes, cpus, external):
    peak = 0
    temp = Path("/sys/class/hwmon").glob("*/name")
    cpu_temps = [path.with_name("temp1_input") for path in temp
                 if path.is_file() and path.read_text().strip() == "k10temp"]
    with (output/'telemetry.jsonl').open('x', buffering=1) as telemetry:
        while any(proc.poll() is None for proc in processes):
            usage = sum(row.get('VmRSS', 0) for proc in processes for row in _tree(proc.pid))
            high_water = max((snapshot(proc.pid)['process'].get('VmHWM', 0) for proc in processes), default=0)
            peak = max(peak, usage, high_water)
            host = snapshot(os.getpid())
            available = _headroom(host)
            stored = _stored(output) + sum(_stored(path) for path in external)
            clocks = {cpu: _sensor(Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq')) for cpu in cpus}
            elapsed = perf_counter()-start
            telemetry.write(json.dumps(dict(elapsed_s=elapsed, aggregate_rss_bytes=usage,
                                            max_individual_hwm_bytes=high_water,
                                            available_bytes=available, output_bytes=stored,
                                            swap_free_bytes=host['host'].get('SwapFree'),
                                            cgroup_memory={group: {k: values.get(k) for k in ('memory.current','memory.peak')}
                                                           for group,values in host['cgroups']['groups'].items()},
                                            cpu_frequency_khz=clocks,
                                            cpu_temp_millicelsius=[_sensor(path) for path in cpu_temps])) + '\n')
            if peak > memory_bytes:
                return peak, 'memory_cap'
            if available < reserve_bytes:
                return peak, 'host_reserve'
            if stored > disk_bytes:
                return peak, 'output_cap'
            if elapsed >= wall_s:
                return peak, 'wall_cap'
            sleep(.1)
    return peak, None


def _validate_output_dirs(output, external):
    """Count external phase outputs once and on the admitted scratch device."""
    roots = [output.resolve(), *external]
    device = output.stat().st_dev
    for index, path in enumerate(roots):
        if (not path.is_dir() or path.stat().st_dev != device
                or any(path.is_relative_to(other) or other.is_relative_to(path) for other in roots[:index])):
            raise ValueError('output trees must be disjoint directories on one scratch device')


def run(spec, output):
    """Preserve logs, telemetry and a receipt for every attempt, including refusals."""
    commands = spec['workers']
    caps = spec['limits']
    if not commands or not all(caps[key] > 0 for key in ('rss_mib', 'disk_mib', 'wall_s')):
        raise ValueError('commands and positive resource caps are required')
    resources = [set(entry['cpus']) for entry in commands]
    if (not all(resources) or not set.union(*resources) <= os.sched_getaffinity(0)
            or len(set.union(*resources)) != sum(map(len, resources))):
        raise ValueError('workers require disjoint allowed CPU sets')
    memory_bytes, disk_bytes = caps['rss_mib']*MIB, caps['disk_mib']*MIB
    reserve_bytes = max(caps.get('reserve_mib', 1024), 1024)*MIB
    output.mkdir(parents=True)
    external = [Path(path).resolve(strict=True) for path in spec.get('additional_output_dirs', [])]
    _validate_output_dirs(output, external)
    write(output/'launch.json', spec)
    child_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    with ExitStack() as stack:
        lock = stack.enter_context((output.parent/'stage1.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX)
        initial = snapshot(os.getpid())
        reason = refuse(initial, disk_usage(output).free, memory_bytes, disk_bytes, reserve_bytes)
        processes = []
        peak = 0
        started = perf_counter()
        try:
            if reason is None:
                for i, command in enumerate(commands):
                    env = os.environ | dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                                            MKL_NUM_THREADS='1', UCX_TLS='self') | command.get('env', {})
                    log = stack.enter_context((output/f'worker_{i}.log').open('x'))
                    argv = ['taskset', '-c', ','.join(map(str, command['cpus'])), *command['argv']]
                    processes.append(subprocess.Popen(argv, cwd=output, env=env, stdout=log,
                                                      stderr=subprocess.STDOUT, start_new_session=True))
                peak, reason = _monitor(processes, output, started, caps['wall_s'], memory_bytes,
                                        disk_bytes, reserve_bytes, sorted(set.union(*resources)), external)
        except BaseException as error:
            reason = f'{type(error).__name__}: {error}'
            raise
        finally:
            for proc in processes:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                proc.wait()
            elapsed = perf_counter()-started
            final_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            exits = [proc.returncode for proc in processes]
            write(output/'receipt.json', dict(reason=reason, exits=exits, wall_s=elapsed,
                  aggregate_sampled_peak_bytes=peak, initial=initial, final=snapshot(os.getpid()),
                  cpu_s=max(0., final_usage.ru_utime+final_usage.ru_stime-child_usage.ru_utime-child_usage.ru_stime),
                  status='refused' if reason and not exits else 'failed' if reason or any(exits) else 'complete'))
    return not reason and all(exit_code == 0 for exit_code in exits)
