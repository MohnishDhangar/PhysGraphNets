"""Attribute archived DFG history differences to fixed physical-time windows."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from physgraph.evaluation.cylinder_study import compare_cylinder_histories
from physgraph.evaluation.cylinder_flow import published_comparison
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.io.manifest import write_manifest


def _windows(a, b, splits):
    full = compare_cylinder_histories(a, b)
    scales = published_comparison({}, CylinderFlowCase(), 0.)['reference']
    ta, tb = (np.array([r['time'] for r in group['rows']]) for group in (a, b))
    ends = [ta[0], *splits, ta[-1]]
    fields = ('drag', 'lift', 'pressure_difference')
    values = {}
    for field, scale in zip(fields, ('max_drag', 'max_lift', 'final_pressure_difference')):
        left = np.array([row[field] for row in a['rows']])
        right = np.interp(ta, tb, [row[field] for row in b['rows']])
        square = ((left-right)/scales[scale])**2
        windows = []
        for lower, upper in zip(ends, ends[1:]):
            t = np.r_[lower, ta[(ta > lower) & (ta < upper)], upper]
            q = np.interp(t, ta, square)
            integral = float(np.sum(np.diff(t)*(q[:-1]+q[1:])/2))
            windows.append(dict(interval=[lower, upper], squared_error_time_integral=integral,
                                normalized_rms=float(np.sqrt(integral/(upper-lower)))))
        total = sum(row['squared_error_time_integral'] for row in windows)
        for row in windows:
            row['fraction_of_squared_history_error'] = row['squared_error_time_integral']/total if total else 0.
        values[field] = windows
    return dict(full=full, windows=values)


def audit_cylinder_refinement(archive, output):
    archive, output = Path(archive), Path(output)
    names = ('level8_dt0.005', 'level16_dt0.005', 'level16_dt0.01')
    histories, digests = {}, {}
    for name in names:
        path = archive/name/'manifest.json'
        raw = path.read_bytes()
        payload = json.loads(raw)
        histories[name] = payload['metrics']['history']
        digests[name] = sha256(raw).hexdigest()
    comparison = dict(
        spatial=_windows(histories[names[0]], histories[names[1]], (2., 4., 6.)),
        temporal=_windows(histories[names[2]], histories[names[1]], (2., 4., 6.)))
    return write_manifest(output, dict(case='DFG2D-3', historical_manifest_sha256=digests,
                          fixed_time_boundaries=[2., 4., 6.]),
                          dict(status='archive_diagnostic', comparisons=comparison), 0.)
