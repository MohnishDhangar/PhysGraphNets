"""Primal interpolation and dual transfer for P2/P1 flow on two meshes."""
import numpy as np
from scipy.sparse import csr_matrix

from physgraph.fem.stokes import p2_basis
from physgraph.fem.thermal_transfer import TriangleSampler


def field_interpolator(space, points, degree, *, zero_extensions=None):
    """Construct the native-basis interpolation matrix at physical queries.

    A cylinder polygon may leave nominal coarse obstacle-trace queries inside
    the finer solid. Only explicitly identified zero-trace queries may be
    extended by zero. Interior and pressure queries never use an extension.
    """
    if degree not in (1, 2):
        raise ValueError('expected P1 or P2')
    mesh = space.mesh
    owners, bary = TriangleSampler(mesh.nodes, mesh.triangles).locate_masked(points)
    inside = owners >= 0
    allowed = np.zeros(len(points), dtype=bool) if zero_extensions is None else zero_extensions
    if allowed.shape != inside.shape or np.any(~inside & ~allowed):
        raise ValueError('flow transfer query is outside the source fluid domain')
    return _interpolation_matrix(space, owners, bary, degree)


def _interpolation_matrix(space, owners, bary, degree):
    mesh = space.mesh
    inside = owners >= 0
    connectivity = mesh.triangles if degree == 1 else space.cells
    weights = bary[inside] if degree == 1 else p2_basis(bary[inside], np.zeros((3, 2)))[0]
    columns = connectivity[owners[inside]]
    rows = np.broadcast_to(np.flatnonzero(inside)[:, None], columns.shape)
    ndofs = len(mesh.nodes) if degree == 1 else len(space.points)
    return csr_matrix((weights.ravel(), (rows.ravel(), columns.ravel())), shape=(len(owners), ndofs))


def velocity_pressure_interpolators(source, target):
    """Reuse native P2 point locations for the P1 vertex subset."""
    sampler = TriangleSampler(source.mesh.nodes, source.mesh.triangles)
    owners, bary = sampler.locate(target.points)
    n_vertices = len(target.mesh.nodes)
    return (_interpolation_matrix(source, owners, bary, 2),
            _interpolation_matrix(source, owners[:n_vertices], bary[:n_vertices], 1))


def obstacle_mask(space):
    """P2 obstacle trace including vertices and facet midpoints."""
    mesh = space.mesh
    edges = mesh.boundary_edges[mesh.boundary_edge_tags == 'cylinder']
    selected = np.zeros(len(space.points), dtype=bool)
    if len(edges):
        from scipy.spatial import cKDTree

        selected[edges] = True
        distance, indices = cKDTree(space.points).query(mesh.nodes[edges].mean(axis=1))
        if np.max(distance) > 1e-12:
            raise ValueError('cylinder edge midpoints missing from P2 space')
        selected[indices] = True
    return selected


def field_mass(space, degree):
    """Consistent FE mass on affine triangles, assembled once for scoring."""
    from physgraph.fem.quadrature import triangle_rule

    if degree not in (1, 2):
        raise ValueError('expected P1 or P2')
    mesh = space.mesh
    triangles = mesh.nodes[mesh.triangles]
    a, b = triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]
    area = .5*(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])
    bary, weights = triangle_rule(4)
    cells = mesh.triangles if degree == 1 else space.cells
    basis = bary if degree == 1 else p2_basis(bary, np.zeros((3, 2)))[0]
    local = basis.T @ (weights[:, None]*basis)
    vals = area[:, None, None]*local
    n = len(mesh.nodes) if degree == 1 else len(space.points)
    rows = np.broadcast_to(cells[:, :, None], vals.shape)
    cols = np.broadcast_to(cells[:, None, :], vals.shape)
    return csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n))


def fe_error(mass, actual, expected):
    delta = actual-expected
    error = float(np.sqrt(max(np.sum(delta*(mass@delta)), 0.)))
    scale = float(np.sqrt(max(np.sum(expected*(mass@expected)), 0.)))
    return dict(l2=error, reference_l2=scale, relative_l2=error/scale if scale else None)
