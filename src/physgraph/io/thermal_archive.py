"""Versioned viewer fixture with individually checksummed typed binary arrays."""
import hashlib
import json
from pathlib import Path

import numpy as np

from physgraph.fem.thermal_transfer import sample_fields


def write_thermal_archive(path, mesh, thermal, flow, provenance):
    """Write one small immutable trajectory with native P1 and P2 DOF ordering."""
    root = Path(path)
    root.mkdir(parents=True, exist_ok=False)
    tags = sorted(set(mesh.boundary_edge_tags))
    values = {
        'points': mesh.nodes, 'triangles': mesh.triangles, 'boundary_edges': mesh.boundary_edges,
        'boundary_tag_ids': [tags.index(tag) for tag in mesh.boundary_edge_tags],
        'temperature_time': thermal.times, 'temperature': thermal.temperature,
        'heat_flux_time': thermal.times[1:],
    }
    fields = {
        'temperature': dict(time='temperature_time', degree=1, units='K',
                            points='points', connectivity='triangles'),
    }
    for descriptor, diagnostic in (
        ('conductive_gradient', 'outward_conductive_gradient'),
        ('dirichlet_reaction', 'outward_dirichlet_reaction'),
        ('advective', 'outward_advective'),
        ('conductive_prescribed', 'outward_conductive_prescribed'),
    ):
        key = 'outward_'+descriptor
        values[key] = [[step[diagnostic][tag] for tag in tags] for step in thermal.diagnostics]
        fields[key] = dict(time='heat_flux_time', location='boundary_tag_integral', units='W/m')
    if flow is not None:
        values.update(velocity_points=flow.space.points, velocity_connectivity=flow.space.cells,
                      velocity_time=flow.times, pressure_time=flow.times[1:],
                      velocity=flow.velocity, pressure=flow.pressure)
        fields.update(
            velocity=dict(time='velocity_time', degree=2, units='m/s',
                          points='velocity_points', connectivity='velocity_connectivity'),
            pressure=dict(time='pressure_time', degree=1, units='m²/s²',
                          points='points', connectivity='triangles',
                          datum='outlet traction', quantity='kinematic pressure'))
    arrays = write_typed_arrays(root, values)
    manifest = dict(schema=1, artifact='physgraph_thermal_trajectory',
                    coordinate_units='m', time_units='s', boundary_tags=tags,
                    provenance=provenance, arrays=arrays, fields=fields)
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    return manifest


def write_typed_arrays(root, values):
    arrays = {}
    for key, value in values.items():
        array = np.asarray(value)
        array = np.ascontiguousarray(array, dtype='<i4' if array.dtype.kind in 'iu' else '<f8')
        if not np.isfinite(array).all():
            raise ValueError(f'nonfinite archive field {key}')
        name = key+'.bin'
        raw = array.tobytes()
        (root/name).write_bytes(raw)
        arrays[key] = dict(path=name, dtype=array.dtype.str, shape=list(array.shape),
                           sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    return arrays


def read_thermal_archive(path):
    """Read the viewer fixture and verify all binary array sizes and digests."""
    root = Path(path)
    meta = json.loads((root/'manifest.json').read_text())
    if meta.get('schema') != 1 or meta.get('artifact') != 'physgraph_thermal_trajectory':
        raise ValueError('unsupported thermal trajectory archive schema')
    data = read_typed_arrays(root, meta['arrays'])
    for name, field in meta['fields'].items():
        times = data[field['time']]
        if (times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
                or len(times) != len(data[name])):
            raise ValueError(f'invalid timestamps for {name}')
    return meta, data


def read_typed_arrays(root, descriptors):
    data = {}
    for key, spec in descriptors.items():
        name = spec['path']
        if name != key+'.bin' or Path(name).name != name or spec['dtype'] not in ('<i4', '<f8'):
            raise ValueError('invalid thermal archive array descriptor')
        raw = (root/name).read_bytes()
        if len(raw) != spec['bytes'] or hashlib.sha256(raw).hexdigest() != spec['sha256']:
            raise ValueError(f'thermal archive checksum mismatch for {key}')
        data[key] = np.frombuffer(raw, dtype=spec['dtype']).reshape(spec['shape'])
    return data


def thermal_archive_probe(meta, arrays, field, frame, points):
    """Sample one stored frame with its declared spatial basis."""
    spec = meta['fields'][field]
    return sample_fields(arrays['points'], arrays['triangles'], arrays[spec['connectivity']],
                         arrays[field][frame], points, spec['degree'])
