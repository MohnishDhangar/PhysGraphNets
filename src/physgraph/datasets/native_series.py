"""A sharded float64 P2/P1 representation of independent native history."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from physgraph.io.flow_checkpoint import mesh_fingerprint
from physgraph.io.flow_archive import _save, exclusive_directory_writer
from physgraph.profiling.flow_linear import file_sha256


SCHEMA = 'physgraph/native-series/1'


def _digest_record(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def publish(root, space, frames, contract, *, chunk_frames=16):
    """Publish a complete autonomous series with implicit rest and no t=0 pressure.

    `frames` yields (positive step, velocity, pressure, diagnostics). Each writer
    owns one trajectory. A catalogue verifies and groups completed manifests separately.
    """
    root = Path(root)
    mesh_id = mesh_fingerprint(space)
    if not 1 <= chunk_frames <= 32 or contract['mesh_sha256'] != mesh_id:
        raise ValueError('invalid chunk budget or mesh identity')
    if (contract['origin'] != 'from_rest' or not 0 < contract['dt_s']
            or not 1 <= contract['saved_every'] <= contract['last_step']
            or contract['last_step'] % contract['saved_every']):
        raise ValueError('invalid rest-origin time contract')
    identity = _digest_record(contract)
    mesh_dir = root/'meshes'/mesh_id
    with exclusive_directory_writer(mesh_dir):
        path = mesh_dir/'mesh.npz'
        values = dict(nodes=space.mesh.nodes, triangles=space.mesh.triangles,
                      boundary_edges=space.mesh.boundary_edges, boundary_tags=space.mesh.boundary_edge_tags,
                      p2_nodes=space.points, p2_cells=space.cells)
        if not path.exists():
            _save(path, **values)
        else:
            with np.load(path, allow_pickle=False) as saved:
                if not all(np.array_equal(saved[name], value) for name, value in values.items()):
                    raise ValueError('conflicting stored mesh layout')
        mesh_hash = file_sha256(path)
    destination = root/'trajectories'/identity
    with exclusive_directory_writer(destination):
        if any(path.name != 'writer.lock' for path in destination.iterdir()):
            raise FileExistsError(f'existing attempt or completed trajectory {destination}')
        chunks, rows, payload = [], [], []

        def flush():
            first, last = payload[0][0], payload[-1][0]
            filename = f'{first:08d}-{last:08d}.npz'
            indices, velocity, pressure = zip(*payload, strict=True)
            _save(destination/filename, steps=np.asarray(indices, dtype=np.int64),
                  velocity=np.asarray(velocity), pressure=np.asarray(pressure))
            chunks.append(dict(file=filename, first=first, last=last, sha256=file_sha256(destination/filename)))
            payload.clear()

        expected = range(contract['saved_every'], contract['last_step']+1, contract['saved_every'])
        for index, (step, u, p, diagnostics) in zip(expected, frames, strict=True):
            if index != step or u.shape != (len(space.points),2) or p.shape != (len(space.mesh.nodes),):
                raise ValueError('invalid field shape or chronological coverage')
            if any(x.dtype != np.float64 or not np.isfinite(x).all() for x in (u,p)):
                raise ValueError('native output requires finite float64 data')
            rows.append(dict(step=index, values=diagnostics))
            payload.append((index, u.copy(), p.copy()))
            if len(payload) == chunk_frames:
                flush()
        if payload:
            flush()
        diagnostic_bytes = json.dumps(rows, allow_nan=False, separators=(',', ':')).encode() + b'\n'
        (destination/'diagnostics.json').write_bytes(diagnostic_bytes)
        index = dict(schema=SCHEMA, trajectory_id=identity, contract=contract, mesh_sha256=mesh_hash,
                     chunks=chunks, diagnostics_sha256=sha256(diagnostic_bytes).hexdigest(),
                     shape_velocity=[len(space.points),2], shape_pressure=[len(space.mesh.nodes)])
        pending = destination/'manifest.incomplete'
        pending.write_text(json.dumps(index, indent=2, sort_keys=True)+'\n')
        pending.replace(destination/'manifest.json')
    return destination


def frames(directory, start, stop):
    """Load intersecting checked chunks only, with exact index and field checks."""
    directory = Path(directory)
    record = json.loads((directory/'manifest.json').read_text())
    contract = record['contract']
    if (record['schema'] != SCHEMA or record['trajectory_id'] != _digest_record(contract)
            or directory.name != record['trajectory_id'] or not 0 <= start < stop <= contract['last_step']+1):
        raise ValueError('unknown schema, trajectory identity or request scope')
    stride = contract['saved_every']
    expected = list(range(stride, contract['last_step']+1, stride))
    offset = 0
    for chunk in record['chunks']:
        first, last = chunk['first'], chunk['last']
        steps = list(range(first, last+1, stride))
        if (not steps or expected[offset:offset+len(steps)] != steps
                or chunk['file'] != f'{first:08d}-{last:08d}.npz'):
            raise ValueError('invalid stored chunk chronology')
        offset += len(steps)
        if last < start or first >= stop:
            continue
        path = directory/chunk['file']
        if file_sha256(path) != chunk['sha256']:
            raise ValueError('chunk digest mismatch')
        with np.load(path, allow_pickle=False) as values:
            u, p = values['velocity'], values['pressure']
            if (not np.array_equal(values['steps'], steps) or u.shape != (len(steps), *record['shape_velocity'])
                    or p.shape != (len(steps), *record['shape_pressure'])
                    or any(x.dtype != np.float64 or not np.isfinite(x).all() for x in (u,p))):
                raise ValueError('invalid stored native chunk')
            for index, left, right in zip(steps, u, p, strict=True):
                if start <= index < stop:
                    yield index, index*contract['dt_s'], left.copy(), right.copy()
    if offset != len(expected):
        raise ValueError('incomplete native-series coverage')
