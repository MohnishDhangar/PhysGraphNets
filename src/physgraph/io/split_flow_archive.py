"""Versioned bounded-memory trajectory for the pressure-split method."""
import json

import numpy as np

from physgraph.io.flow_archive import _atomic, _json, _load, _save


def _write_index(path, index):
    _atomic(path, lambda stream: stream.write((_json(index)+'\n').encode()))


class SplitFlowArchive:
    """The index is the commit point. Callers hold the directory writer lock."""

    def __init__(self, path, contract, points, mesh, *, resume):
        self.path, self.contract = path, contract
        self.index_path = path/'index.json'
        self.shape = (len(points), len(mesh.nodes))
        if resume:
            self.index = json.loads(self.index_path.read_text())
            if self.index.get('schema') != 1 or self.index.get('contract') != contract:
                raise ValueError('incompatible split archive (scheme, mesh, parameters or runtime)')
            saved = _load(path/'mesh.npz')
            expected = {'velocity_points': points, 'nodes': mesh.nodes, 'triangles': mesh.triangles,
                        'boundary_edges': mesh.boundary_edges, 'boundary_edge_tags': mesh.boundary_edge_tags}
            if set(saved) != set(expected) or any(not np.array_equal(value, saved[key])
                                                  for key, value in expected.items()):
                raise ValueError('split archive mesh and tags disagree')
        else:
            self.index = dict(schema=1, contract=contract, chunks=[], completed_steps=0)
            _save(path/'mesh.npz', nodes=mesh.nodes, triangles=mesh.triangles, velocity_points=points,
                  boundary_edges=mesh.boundary_edges, boundary_edge_tags=mesh.boundary_edge_tags)
            _write_index(self.index_path, self.index)

    def append(self, rows, initial, u, p):
        first, last = rows[0]['step'], rows[-1]['step']
        label = f'chunk_{first:05d}_{last:05d}.npz'
        if first != self.index['completed_steps']+1 or len(rows) != last-first+1:
            raise ValueError('noncontiguous split archive append')
        times = self.contract['dt']*np.arange(first, last+1)
        _save(self.path/label, velocity_times=np.r_[self.contract['dt']*(first-1), times],
              pressure_times=times, velocity=np.concatenate((initial[None], u)),
              pressure=np.asarray(p), rows=np.array(_json(rows)))
        entry = dict(first=first, last=last, file=label)
        self.index = dict(self.index, chunks=self.index['chunks']+[entry], completed_steps=last)
        _write_index(self.index_path, self.index)

    def committed(self):
        previous = None
        expected_step = 1
        nv, npres = self.shape
        for entry in self.index['chunks']:
            first, last = entry['first'], entry['last']
            if first != expected_step or last < first or entry['file'] != f'chunk_{first:05d}_{last:05d}.npz':
                raise ValueError('split archive index is not contiguous')
            chunk = _load(self.path/entry['file'])
            times = self.contract['dt']*np.arange(first-1, last+1)
            u, p = chunk['velocity'], chunk['pressure']
            rows = json.loads(str(chunk['rows']))
            if (not np.array_equal(chunk['velocity_times'], times)
                or not np.array_equal(chunk['pressure_times'], times[1:])
                or u.shape != (len(times), nv, 2) or p.shape != (len(times)-1, npres)
                or u.dtype != np.float64 or p.dtype != np.float64
                or not np.isfinite(u).all() or not np.isfinite(p).all()
                or len(rows) != last-first+1
                or any((row['step'], row['time'], row['pressure_time']) != (step, time, time)
                       for row, step, time in zip(rows, range(first, last+1), times[1:]))
                or (previous is not None and not np.array_equal(previous, u[0]))):
                raise ValueError('invalid split archive state, field availability or time grid')
            previous = u[-1].copy()
            expected_step = last+1
            yield rows, u, p
        if expected_step != self.index['completed_steps']+1:
            raise ValueError('inconsistent split archive completed steps')
