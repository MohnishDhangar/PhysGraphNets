"""Strict public admission and recovery around the immutable schema-2 N1 worker.

Keep trajectory.py byte-identical so the original source-bound prefixes can
still be read and continued. A durable segment and an attempt receipt have
different lifetimes. A missing receipt never supplies a missing segment.
"""
from contextlib import contextmanager
import fcntl
import math
import os
from pathlib import Path
from time import perf_counter
import uuid

from physgraph.experiments.stage3b.seals import sync_directory
from . import trajectory as worker
from .build import launcher
from .records import (DT, STEPS, STRIDE, PROBES, digest, identity, publish,
                      read, require, resources)


def check_versions(roots, run_id, paths, tip, *, complete=False):
    """Reject *any* inconsistent seal or attempt, including in an earlier version."""
    tips = {0: None}
    for j, path in enumerate(paths, 1):
        tips[j*STRIDE] = digest(path/'segment.json')
    last = len(paths)*STRIDE
    require(last <= STEPS and tips[last] == tip, 'wrong last digest')
    seals = []
    for root in roots:
        for item in root.glob('launcher-*.json'):
            require(read(item)['run_id']==run_id,'wrong launcher identity')
        seal = root/'complete.json'
        if seal.exists():
            seals.append(seal)
            require(last == STEPS and read(seal) == worker.completion(run_id, tip),
                    'contradictory completion seal')
        for folder in root.glob('attempt-*'):
            prepared, start, end = (folder/k for k in ('prepared.json', 'start.json', 'end.json'))
            if prepared.exists():
                info = read(prepared)
                require(info['run_id'] == run_id and info['status'] == 'PREPARED', 'wrong attempt identity')
            if not start.exists():
                require(not end.exists(), 'receipt without a start')
                continue  # The process may have stopped while preparing.
            row = read(start)
            first = row['start']
            require(prepared.exists() and row['status'] == 'RUNNING' and first in tips
                    and tips[first] == row['parent'], 'wrong attempt parent')
            if end.exists():
                info = read(end)
                stop = info['last']
                expected = 'COMPLETE' if stop == STEPS else 'VERSION_COMPLETE'
                require(info['start'] == first and first <= stop and stop in tips
                        and info['tip'] == tips[stop] and info['status'] == expected,
                        'contradictory version receipt')
    require(len(seals) <= 1, 'duplicate completion seal')
    if complete:
        require(last == STEPS and len(seals) == 1, 'incomplete trajectory or missing completion seal')
    return bool(seals)


def chain(d, config, roots, *, complete=False):
    roots = list(roots)
    require(len({p.resolve() for p in roots}) == len(roots), 'duplicate source root')
    require(config == worker.configuration(d, config['job']), 'unresolved run identity')
    paths, tip, samples, dense = worker.chain(d, config, roots)
    check_versions(roots, identity(config), paths, tip, complete=complete)
    if complete:
        require(len(samples) == STEPS//STRIDE and len(dense) == 2001, 'incomplete clocks')
    for path, sample in zip(paths, samples, strict=True):
        obs = read(path/'observations.json')
        for step in obs['steps']:
            require(all(math.isfinite(step[k]) and step[k] >= 0 for k in
                        ('weak_internal','nonlinear_residual','linear_residual')),
                    'nonfinite or negative step diagnostic')
            require(step['weak_internal'] <= config['nonlinear']['internal_continuity'],
                    'internal continuity')
            if (step['step']-1) % 4 == 0 or step['step'] == 2:
                require(step['refresh'] is True, 'missing scheduled N1 refresh')
        for row in [sample, *obs['dense']]:
            require(all(math.isfinite(row[k]) for k in
                        (*PROBES, 'pressure_lift','pressure_drag','viscous_lift','viscous_drag','lift')),
                    'nonfinite diagnostic')
            require(abs(row['lift']-row['pressure_lift']-row['viscous_lift']) < 2e-13, 'lift split')
        require(abs(sample['drag']-sample['pressure_drag']-sample['viscous_drag']) < 2e-13, 'drag split')
        require(sample['time_s'] == sample['step']*DT, 'bad diagnostic clock')
        if obs['dense']:
            require(all(abs(sample[k]-v) < 2e-13 for k,v in obs['dense'][-1].items()),
                    'dense and primary clocks disagree')
    return paths, tip, samples, dense


@contextmanager
def writer(root):
    """One writer per local POSIX directory. Never modify immutable input roots."""
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ('resolved.json.pending', 'complete.json.pending'):
            pending = root/name
            if pending.is_file():
                pending.rename(root/('.interrupted-'+uuid.uuid4().hex+'-'+name))
                os.fsync(fd)
        yield
    finally:
        os.close(fd)


def execute(d, job, root, *, prior=(), until=STEPS, seconds=3600, setup=0.):
    """Resume the pinned worker, or finish a verified unsealed horizon with no solve."""
    require(until in range(STRIDE, STEPS+1, STRIDE) and seconds > 0, 'invalid stop')
    started = perf_counter()
    root = Path(root)
    config = worker.configuration(d, job)
    roots = [*prior, root]
    run_id = identity(config)
    with writer(root):
        if not (root/'resolved.json').exists():
            require(not any(root.glob('segment-*')) and not (root/'complete.json').exists(),
                    'published state without resolved configuration')
            publish(root/'resolved.json', config)
        paths, tip, _, _ = chain(d, config, roots)
        step = len(paths)*STRIDE
        require(step <= until, 'stop precedes checkpoint')
        if step == STEPS:
            require(not any((p/'complete.json').exists() for p in roots), 'trajectory already complete')
            record = worker.completion(run_id, tip)
            publish(root/'complete.json', record)
            chain(d, config, roots, complete=True)
            publish(root/'finalization.json', dict(**record, new_steps=0, wall_s=perf_counter()-started))
            return record
        publish(root/('launcher-'+uuid.uuid4().hex+'.json'),
                dict(run_id=run_id,job=job,parent=tip,first=step+1,until=until,**launcher()))
        preflight = perf_counter()-started
        require(seconds > preflight, 'insufficient validation budget')
        return worker.execute(d, job, root, prior=prior, until=until,
                              seconds=seconds-preflight, setup=setup+preflight)
