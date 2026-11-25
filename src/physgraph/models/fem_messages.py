"""Local FEM-weighted graph messages; no labels or reference solves.

Each step is damped Jacobi on the assembled weak operator. For PSD three-node
local matrices, A <= 3 diag(A), so damping 1/2 is energy-stable on constrained
DOFs. This is numerical correction, not a pure learned inference architecture.
"""
import torch
from functools import lru_cache
import numpy as np


def _scaled_rhs_residual(residual_norm, rhs_norm, rtol, atol):
    """Scale the residual with the denominator used by the stopping test.

    Plain ``||r|| / ||b||`` is ill-conditioned when ``b`` is tiny, although
    the absolute tolerance still defines a valid stopping criterion. This
    quantity stays at or below ``rtol`` whenever the solve has converged.
    """
    denominator = max(float(rhs_norm), float(atol)/float(rtol), 1e-30)
    return float(residual_norm)/denominator


def local_fem_correction(prediction, operator, steps=4):
    if type(steps) is not int or steps < 0:
        raise ValueError('correction steps must be a nonnegative integer')
    field = operator.constrain(prediction)
    diagonal = torch.zeros_like(field).index_add(
        0, operator.triangles.flatten(), operator.matrices.diagonal(dim1=1, dim2=2).flatten())
    if torch.any(diagonal <= 0) or not torch.isfinite(diagonal).all():
        raise ValueError('positive finite FEM diagonal required')
    for _ in range(steps):
        residual = operator.residual(field, free_only=False)
        field = operator.constrain(field-.5*residual/diagonal)
    return field


def apply_operator(field, operator):
    """Matrix-free A times one or multiple nodal columns, without loads."""
    scalar = field.ndim == 1
    columns = field[:, None] if scalar else field
    local = torch.einsum('eij,ejm->eim', operator.matrices, columns[operator.triangles])
    result = torch.zeros_like(columns).index_add(0, operator.triangles.flatten(), local.reshape(-1, columns.shape[1]))
    return result[:, 0] if scalar else result


@lru_cache(maxsize=32)
def prepare_coarse_space(operator, nodes, coarse_size):
    """Deterministic smoothed aggregation from physical coordinates, no labels.

    At most one coarse DOF per eight free nodes, with a caller-specified cap.
    The one-free-DOF case is trivially exact; larger graphs retain a proper
    coarse subspace rather than silently solving the fine system exactly.
    Cached tensors depend only on immutable physical inputs, not model weights.
    """
    free = operator.free
    count = min(coarse_size, max(1, len(free)//8))
    xy = nodes[free, :2].numpy()
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    selected = [int(order[0])]
    distances = np.sum((xy-xy[selected[0]])**2, axis=1)
    for _ in range(1, count):
        index = int(order[np.argmax(distances[order])])
        selected.append(index)
        distances = np.minimum(distances, np.sum((xy-xy[index])**2, axis=1))
    nearest = np.argmin(np.sum((xy[:, None]-xy[selected][None])**2, axis=2), axis=1)
    prolongation = torch.zeros((len(nodes), count), dtype=torch.float64)
    prolongation[free, torch.tensor(nearest)] = 1.
    diagonal = torch.zeros(len(nodes), dtype=torch.float64).index_add(
        0, operator.triangles.flatten(), operator.matrices.diagonal(dim1=1, dim2=2).flatten())
    for _ in range(2):
        prolongation = prolongation-.5*apply_operator(prolongation, operator)/diagonal[:, None]
        prolongation[operator.prescribed] = 0.
    coarse = prolongation.T @ apply_operator(prolongation, operator)
    return prolongation, torch.linalg.cholesky(coarse)


def two_level_correction(prediction, operator, nodes, steps=4, coarse_size=8):
    if type(coarse_size) is not int or coarse_size < 1 or type(steps) is not int or steps < 2:
        raise ValueError('two-level correction requires positive coarse size and at least two fine steps')
    field = local_fem_correction(prediction, operator, steps//2)
    prolongation, cholesky = prepare_coarse_space(operator, nodes, coarse_size)
    residual = operator.residual(field, free_only=False)
    # Dirichlet rows of P vanish, so constrained reactions cannot enter the solve.
    coarse_rhs = prolongation.T @ residual
    update = torch.cholesky_solve(coarse_rhs[:, None], cholesky)[:, 0]
    field = operator.constrain(field-prolongation @ update)
    return local_fem_correction(field, operator, steps-steps//2)


def conjugate_gradient_correction(prediction, operator, *, rtol=1e-10, atol=1e-12,
                                  max_iterations=None):
    """Solve the free P1 equations from an arbitrary initial field with PCG.

    The stopping target is tied to the assembled right-hand-side norm, so a
    warm start and a zero start are compared at the same equation accuracy.
    Dirichlet values are imposed before every residual evaluation and never
    become Krylov unknowns. Returns the corrected field and an iteration audit.
    """
    if not np.isfinite([rtol, atol]).all() or rtol <= 0 or atol < 0:
        raise ValueError('rtol must be positive and atol nonnegative')
    free = operator.free
    if max_iterations is None:
        max_iterations = max(1, len(free))
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError('max_iterations must be a positive integer')
    field = operator.constrain(prediction).clone()
    diagonal_full = torch.zeros_like(field).index_add(
        0, operator.triangles.flatten(), operator.matrices.diagonal(dim1=1, dim2=2).flatten())
    diagonal = diagonal_full[free]
    if torch.any(diagonal <= 0) or not torch.isfinite(diagonal).all():
        raise ValueError('positive finite FEM diagonal required')

    applied = apply_operator(field, operator)
    residual_full = operator.residual(field, free_only=False)
    rhs = applied[free]-residual_full[free]
    rhs_norm = float(torch.linalg.vector_norm(rhs))
    target = max(float(atol), float(rtol)*rhs_norm)
    residual = -residual_full[free]
    initial_norm = float(torch.linalg.vector_norm(residual))
    if initial_norm <= target:
        return field, dict(converged=True, iterations=0, initial_residual=initial_norm,
                           final_residual=initial_norm, rhs_norm=rhs_norm,
                           relative_rhs_residual=_scaled_rhs_residual(initial_norm, rhs_norm, rtol, atol),
                           convergence_factor=1.0)

    z = residual/diagonal
    direction = z.clone()
    rz = torch.dot(residual, z)
    iterations = 0
    for iterations in range(1, max_iterations+1):
        full_direction = torch.zeros_like(field).index_copy(0, free, direction)
        action = apply_operator(full_direction, operator)[free]
        curvature = torch.dot(direction, action)
        if not torch.isfinite(curvature) or curvature <= 0:
            raise ValueError('FEM operator is not positive definite on free DOFs')
        alpha = rz/curvature
        field = field.index_copy(0, free, field[free]+alpha*direction)
        field = operator.constrain(field)
        residual = residual-alpha*action
        residual_norm = float(torch.linalg.vector_norm(residual))
        if residual_norm <= target:
            break
        z = residual/diagonal
        next_rz = torch.dot(residual, z)
        direction = z+(next_rz/rz)*direction
        rz = next_rz
    else:
        iterations = max_iterations
        residual_norm = float(torch.linalg.vector_norm(residual))
    converged = residual_norm <= target
    factor = (residual_norm/max(initial_norm, 1e-30))**(1/max(iterations, 1))
    return field, dict(converged=bool(converged), iterations=iterations,
                       initial_residual=initial_norm, final_residual=residual_norm,
                       rhs_norm=rhs_norm,
                       relative_rhs_residual=_scaled_rhs_residual(residual_norm, rhs_norm, rtol, atol),
                       convergence_factor=float(factor))


def _geometric_transfer(matrix, coordinates, coarse_count):
    """Sparse smoothed aggregation transfer with deterministic geometric seeds."""
    from scipy.sparse import coo_matrix, diags
    count = len(coordinates)
    xy = np.asarray(coordinates, dtype=float)
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    selected = [int(order[0])]
    distances = np.sum((xy-xy[selected[0]])**2, axis=1)
    for _ in range(1, coarse_count):
        index = int(order[np.argmax(distances[order])])
        selected.append(index)
        distances = np.minimum(distances, np.sum((xy-xy[index])**2, axis=1))
    centers = xy[selected]
    nearest = np.argmin(np.sum((xy[:, None]-centers[None])**2, axis=2), axis=1)
    injection = coo_matrix((np.ones(count), (np.arange(count), nearest)),
                           shape=(count, coarse_count)).tocsr()
    diagonal = np.maximum(matrix.diagonal(), np.finfo(float).tiny)
    prolongation = (injection-.5*diags(1/diagonal)@(matrix@injection)).tocsr()
    # Preserve constants while retaining a sparse, local interpolation stencil.
    row_sum = np.asarray(prolongation.sum(axis=1)).ravel()
    row_scale = np.divide(1., row_sum, out=np.ones_like(row_sum), where=np.abs(row_sum) > 1e-12)
    prolongation = (diags(row_scale)@prolongation).tocsr()
    return prolongation, centers


@lru_cache(maxsize=24)
def prepare_multilevel_hierarchy(operator, nodes, coarse_size=24, coarse_fraction=.5):
    """Build a Galerkin hierarchy whose coarse dimension grows with the mesh.

    The free matrix is assembled as SciPy CSR from the element matrices. Each
    subsequent sparse operator is exactly Galerkin, P.T A P. Only the small
    coarsest matrix is converted to dense form for its direct solve.
    """
    from scipy.sparse import coo_matrix
    free = operator.free
    n = len(free)
    if type(coarse_size) is not int or coarse_size < 2 or not 0 < coarse_fraction < 1:
        raise ValueError('coarse_size >= 2 and 0 < coarse_fraction < 1 required')
    tri = operator.triangles.numpy()
    values = operator.matrices.detach().numpy()
    mapping = np.full(len(operator.values), -1, dtype=np.int64)
    mapping[free.numpy()] = np.arange(n)
    local_mapping = mapping[tri]
    rows = np.broadcast_to(local_mapping[:, :, None], (len(tri), 3, 3)).reshape(-1)
    cols = np.broadcast_to(local_mapping[:, None, :], (len(tri), 3, 3)).reshape(-1)
    keep = (rows >= 0) & (cols >= 0)
    matrix = coo_matrix((values.reshape(-1)[keep], (rows[keep], cols[keep])),
                        shape=(n, n)).tocsr()
    matrix = (.5*(matrix+matrix.T)).tocsr()
    coordinates = nodes[free, :2].numpy()
    levels = []
    while matrix.shape[0] > coarse_size:
        count = max(coarse_size, int(np.ceil(matrix.shape[0]*coarse_fraction)))
        count = min(count, matrix.shape[0]-1)
        prolongation, coarse_coordinates = _geometric_transfer(matrix, coordinates, count)
        coarse = (prolongation.T@matrix@prolongation).tocsr()
        coarse = (.5*(coarse+coarse.T)).tocsr()
        levels.append((matrix, prolongation))
        matrix, coordinates = coarse, coarse_coordinates
    return tuple(levels), matrix


def _v_cycle(levels, coarsest, level, rhs):
    from scipy.sparse.linalg import spsolve
    if level == len(levels):
        return np.asarray(spsolve(coarsest, rhs), dtype=float)
    matrix, prolongation = levels[level]
    diagonal = np.maximum(matrix.diagonal(), np.finfo(float).tiny)
    estimate = np.zeros_like(rhs)
    for _ in range(2):
        estimate = estimate+.5*(rhs-matrix.dot(estimate))/diagonal
    residual = rhs-matrix@estimate
    estimate = estimate+prolongation.dot(_v_cycle(levels, coarsest, level+1,
                                                   prolongation.T.dot(residual)))
    for _ in range(2):
        estimate = estimate+.5*(rhs-matrix.dot(estimate))/diagonal
    return estimate


def multilevel_fem_correction(prediction, operator, nodes, *, rtol=1e-8, atol=1e-12,
                               max_cycles=30, coarse_size=24, coarse_fraction=.5):
    """Residual-controlled geometric Galerkin V-cycle correction.

    Unlike the legacy eight-DOF coarse correction, the coarsest basis expands
    proportionally with the free-DOF count and is recursively reduced. The
    return diagnostics make a failed reduction visible to callers.
    """
    if not np.isfinite([rtol, atol, coarse_fraction]).all() or rtol <= 0 or atol < 0:
        raise ValueError('invalid multilevel tolerances')
    if type(max_cycles) is not int or max_cycles < 1:
        raise ValueError('max_cycles must be positive')
    free = operator.free
    field = operator.constrain(prediction).clone()
    levels, coarsest = prepare_multilevel_hierarchy(operator, nodes, coarse_size, coarse_fraction)
    matrix = levels[0][0] if levels else coarsest
    x = field[free].detach().numpy().copy()
    residual = -operator.residual(field).detach().numpy()
    rhs = matrix.dot(x)+residual
    rhs_norm = float(np.linalg.norm(rhs))
    target = max(float(atol), float(rtol)*rhs_norm)
    current = rhs-matrix.dot(x)
    initial = float(np.linalg.norm(current))
    cycles = 0
    for cycles in range(1, max_cycles+1):
        correction = _v_cycle(levels, coarsest, 0, current)
        x += correction
        current = rhs-matrix.dot(x)
        if float(np.linalg.norm(current)) <= target:
            break
    field = operator.constrain(field.index_copy(0, free, torch.as_tensor(x, dtype=field.dtype)))
    final = float(np.linalg.norm(current))
    coarse_sizes = [int(a.shape[0]) for a, _ in levels]+[int(coarsest.shape[0])]
    return field, dict(converged=final <= target, cycles=cycles,
                       hierarchy_sizes=coarse_sizes, initial_residual=initial,
                       final_residual=final, rhs_norm=rhs_norm,
                       relative_rhs_residual=_scaled_rhs_residual(final, rhs_norm, rtol, atol),
                       convergence_factor=(final/max(initial, 1e-30))**(1/max(cycles, 1)))


def multilevel_pcg_correction(prediction, operator, nodes, *, rtol=1e-10, atol=1e-12,
                              max_iterations=None, coarse_size=24, coarse_fraction=.5):
    """PCG correction using the symmetric Galerkin V-cycle as preconditioner."""
    if not np.isfinite([rtol, atol, coarse_fraction]).all() or rtol <= 0 or atol < 0:
        raise ValueError('invalid multilevel PCG tolerances')
    free = operator.free
    if max_iterations is None:
        max_iterations = max(1, len(free))
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError('max_iterations must be positive')
    levels, coarsest = prepare_multilevel_hierarchy(operator, nodes, coarse_size, coarse_fraction)
    field = operator.constrain(prediction).clone()
    matrix = levels[0][0] if levels else coarsest
    x = field[free].detach().numpy().copy()
    residual = -operator.residual(field).detach().numpy()
    rhs = matrix.dot(x)+residual
    rhs_norm = float(np.linalg.norm(rhs))
    target = max(float(atol), float(rtol)*rhs_norm)
    residual = rhs-matrix.dot(x)
    initial = float(np.linalg.norm(residual))
    hierarchy_sizes = [int(a.shape[0]) for a, _ in levels]+[int(coarsest.shape[0])]
    if initial <= target:
        return field, dict(converged=True, iterations=0, initial_residual=initial,
                           final_residual=initial, rhs_norm=rhs_norm,
                           relative_rhs_residual=_scaled_rhs_residual(initial, rhs_norm, rtol, atol),
                           convergence_factor=1.0, hierarchy_sizes=hierarchy_sizes)
    preconditioned = _v_cycle(levels, coarsest, 0, residual)
    direction = preconditioned.copy()
    product = float(np.dot(residual, preconditioned))
    residual_norm = initial
    for iteration in range(1, max_iterations+1):
        action = matrix.dot(direction)
        curvature = float(np.dot(direction, action))
        if not np.isfinite(curvature) or curvature <= 0 or product <= 0:
            raise ValueError('Galerkin preconditioner/operator is not positive definite')
        alpha = product/curvature
        x += alpha*direction
        residual = residual-alpha*action
        residual_norm = float(np.linalg.norm(residual))
        if residual_norm <= target:
            break
        next_preconditioned = _v_cycle(levels, coarsest, 0, residual)
        next_product = float(np.dot(residual, next_preconditioned))
        direction = next_preconditioned+(next_product/product)*direction
        preconditioned, product = next_preconditioned, next_product
    converged = residual_norm <= target
    field = operator.constrain(field.index_copy(0, free, torch.as_tensor(x, dtype=field.dtype)))
    return field, dict(converged=bool(converged), iterations=iteration,
                       initial_residual=initial, final_residual=residual_norm,
                       rhs_norm=rhs_norm,
                       relative_rhs_residual=_scaled_rhs_residual(residual_norm, rhs_norm, rtol, atol),
                       convergence_factor=(residual_norm/max(initial, 1e-30))**(1/max(iteration, 1)),
                       hierarchy_sizes=hierarchy_sizes)
