"""Explicit map from a permuted P2 vector space into the native vertex-first basis."""

import numpy as np

from physgraph.fem.stokes import taylor_hood_space

from .geometry import check


def native_order(source):
    target = taylor_hood_space(source.mesh)
    n = len(target.points)
    check(
        source.points.shape == target.points.shape
        and source.cells.shape == target.cells.shape
        and source.boundary.shape == target.boundary.shape
        and source.cells.dtype.kind in "iu"
        and np.all((source.cells >= 0) & (source.cells < n)),
        "invalid P2 space size or indices",
    )
    order = np.empty(n, dtype=np.int64)
    order[target.cells] = source.cells
    check(
        np.array_equal(order[target.cells], source.cells)
        and np.array_equal(np.sort(order), np.arange(n))
        and np.array_equal(source.points[order], target.points)
        and np.array_equal(source.boundary[order], target.boundary),
        "inconsistent local P2 numbering or boundary",
    )
    return target, order
