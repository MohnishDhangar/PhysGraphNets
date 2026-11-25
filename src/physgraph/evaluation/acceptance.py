"""Numerical acceptance is separate from successful program execution."""
import math

import numpy as np

METRICS = ('relative_l2', 'relative_h1_seminorm', 'absolute_l2', 'absolute_h1_seminorm',
           'neumann_flux_rms', 'neumann_flux_relative_rms', 'max_neumann_flux_error', 'max_nodal_error', 'max_boundary_error', 'holdout_residual_rms', 'holdout_residual_relative_rms')


def validate_thresholds(thresholds):
    if thresholds is None:
        return
    if not isinstance(thresholds, dict) or not thresholds or set(thresholds)-set(METRICS):
        raise ValueError('acceptance must be a nonempty mapping of supported error metrics')
    for value in thresholds.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('acceptance thresholds must be finite nonnegative numbers')


def assess(metrics, thresholds):
    validate_thresholds(thresholds)
    if thresholds is None:
        return {'status': 'not_assessed'}
    checks = {key: math.isfinite(metrics[key]) and metrics[key] <= limit for key, limit in thresholds.items()}
    return {'status': 'passed' if all(checks.values()) else 'failed', 'checks': checks}


def validate_grouped_criteria(criteria):
    """Validate limits on statistics of a group of experiment rows."""
    if not isinstance(criteria, dict) or not criteria:
        raise ValueError('qualification criteria must be nonempty')
    for metric, thresholds in criteria.items():
        if not isinstance(metric, str) or not metric or not isinstance(thresholds, dict) or not thresholds:
            raise ValueError('qualification criteria require a nonempty threshold map for each metric')
        if set(thresholds) - {'mean', 'median', 'std', 'max'} or any(
            type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0
            for limit in thresholds.values()
        ):
            raise ValueError('qualification criteria require supported statistics and finite nonnegative limits')


def qualification_values(rows, metric):
    values = [row.get(metric) for row in rows]
    if not values or any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError(f'missing/nonfinite qualification metric: {metric}')
    return np.asarray(values, dtype=float)


def error_statistics(values):
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                std=float(values.std()), max=float(values.max()))
