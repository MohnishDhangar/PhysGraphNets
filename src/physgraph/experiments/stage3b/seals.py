"""Immutable records for solver output and accepted restart states."""
import hashlib
import json
import os
from time import monotonic
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def record(path):
    return {'bytes': path.stat().st_size, 'sha256': digest(path)}


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, obj):
    pending = path.with_name(path.name+'.pending')
    with pending.open('x') as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.link(pending, path)  # Atomic publication without replacing a previous seal.
    pending.unlink()
    sync_directory(path.parent)


def seal_checkpoint(path, step, contract, parent):
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    publish(path.with_suffix('.seal.json'), dict(schema=1, step=step, file=record(path),
                                                contract=contract, parent=parent))


def verify_checkpoint(path, step, contract):
    seal = read(path.with_suffix('.seal.json'))
    if (seal['schema'], seal['step'], seal['contract'], seal['file']) != (1, step, contract, record(path)):
        raise ValueError('checkpoint seal or run contract mismatch')
    return seal


def safe_file(root, name):
    path = root/name
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError(f'invalid manifest member {name}')
    return resolved


def complete(root, contract, parent, first, last, checkpoint, spools, calibration):
    started = monotonic()
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            if path.suffix in {'.pending', '.tmp'}:
                raise ValueError(f'uncommitted file {path}')
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
            files[path.relative_to(root).as_posix()] = record(path)
    publish(root/'COMPLETE.json', dict(schema=1, contract=contract, parent=parent,
            accepted=[first,last], checkpoint=checkpoint.relative_to(root).as_posix(),
            spools=spools, files=files, calibration=calibration|dict(seal_s=monotonic()-started)))


def verify(root):
    manifest = read(root/'COMPLETE.json')
    first,last = manifest['accepted']
    checkpoint = manifest['checkpoint']
    if (manifest['schema'] != 1 or not 1 <= first <= last
            or checkpoint not in manifest['files']):
        raise ValueError('invalid completion manifest')
    for name, expected in manifest['files'].items():
        if record(safe_file(root,name)) != expected:
            raise ValueError(f'corrupt output {name}')
    for name, width in manifest['spools'].items():
        if manifest['files'][name]['bytes'] != width*(last-first+1):
            raise ValueError(f'torn field spool {name}')
    verify_checkpoint(safe_file(root,checkpoint), last, manifest['contract'])
    return manifest
