"""Label-free, differentiable P1 diffusion/reaction weak residuals.

Only geometry, coefficient samples and prescribed boundary data are prepared.
The SciPy FEM assembler and its solution are deliberately not used here.
"""
from dataclasses import dataclass

import numpy as np
import torch

from physgraph.fem.boundary import partition_boundary
from physgraph.fem.quadrature import interval_rule, triangle_rule
from physgraph.physics.base import sample_scalar


def element_residual(values, matrices, loads):
    """Batched local R_e = A_e u_e - F_e, retaining autograd in every input."""
    return torch.einsum('eij,ej->ei', matrices, values) - loads


@dataclass(frozen=True)
class WeakForm:
    triangles: torch.Tensor
    matrices: torch.Tensor
    loads: torch.Tensor
    boundary_load: torch.Tensor
    prescribed: torch.Tensor
    values: torch.Tensor
    free: torch.Tensor
    mass: torch.Tensor
    scale: float
    mass_factor: float
    cholesky: torch.Tensor | None

    def constrain(self, prediction):
        if prediction.shape != self.values.shape:
            raise ValueError('prediction must have one scalar per node')
        if prediction.dtype != self.values.dtype or prediction.device != self.values.device:
            raise ValueError('prediction must match operator precision/device')
        return torch.where(self.prescribed, self.values, prediction)

    def residual(self, prediction, *, free_only=True):
        field = self.constrain(prediction)
        local = element_residual(field[self.triangles], self.matrices, self.loads)
        result = torch.zeros_like(field).index_add(0, self.triangles.flatten(), local.flatten())
        result = result - self.boundary_load
        return result[self.free] if free_only else result

    def potential(self, prediction):
        """Return the signed FEM potential on the admissible nodal field."""
        field = self.constrain(prediction)
        values = field[self.triangles]
        quadratic = torch.einsum('ei,eij,ej->', values, self.matrices, values)
        return .5*quadratic - (self.loads*values).sum() - self.boundary_load.dot(field)

    def loss(self, prediction, norm='energy'):
        if norm == 'potential':
            return 2*self.potential(prediction)/self.scale
        r = self.residual(prediction)
        if norm == 'energy':
            if self.cholesky is None:
                raise ValueError('energy norm was not prepared; use mass or a smaller mesh')
            z = torch.linalg.solve_triangular(self.cholesky, r[:, None], upper=False)
            squared = z.square().sum()
        elif norm == 'mass':
            squared = (r.square()/self.mass[self.free]).sum()*self.mass_factor
        else:
            raise ValueError('physics objective must be energy, mass or potential')
        return squared/self.scale


def prepare_weak_form(mesh, problem, quadrature_order=4, *, energy_limit=1024):
    """Prepare CPU FP64 operators without labels. Dense energy norm is bounded.

    Energy norm: R_I^T A_II^-1 R_I, the exact discrete energy error squared.
    Mass alternative: |Omega|/mean(k) R_I^T D_II^-1 R_I with lumped mass D.
    No inverse or global matrix is used for residual assembly.
    """
    if type(quadrature_order) is not int or quadrature_order < 2:
        raise ValueError('quadrature order must be an integer >= 2')
    if type(energy_limit) is not int or energy_limit < 0:
        raise ValueError('energy_limit must be a nonnegative integer')
    tri = torch.tensor(np.array(mesh.triangles), dtype=torch.long)
    vertices = torch.tensor(mesh.nodes, dtype=torch.float64)[tri]
    a, b, c = vertices.unbind(1)
    twice = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    if not torch.isfinite(twice).all() or torch.any(twice <= 0):
        raise ValueError('weak form requires positive CCW triangle areas')
    area = twice/2
    gradients = torch.stack((torch.stack((b[:, 1]-c[:, 1], c[:, 0]-b[:, 0]), 1),
                             torch.stack((c[:, 1]-a[:, 1], a[:, 0]-c[:, 0]), 1),
                             torch.stack((a[:, 1]-b[:, 1], b[:, 0]-a[:, 0]), 1)), 1)/twice[:, None, None]
    bary, weights = triangle_rule(quadrature_order)
    shape, w = torch.tensor(bary), torch.tensor(weights)
    points = torch.einsum('qi,eid->eqd', shape, vertices).numpy().reshape(-1, 2)
    k, reaction, forcing = [torch.tensor(sample_scalar(fn, points, name)).reshape(len(tri), -1)
                            for fn, name in ((problem.diffusion, 'diffusion'),
                                             (problem.reaction, 'reaction'), (problem.forcing, 'forcing'))]
    if torch.any(k <= 0) or torch.any(reaction < 0):
        raise ValueError('require positive diffusion and nonnegative reaction')
    matrices = area[:, None, None]*(torch.einsum('eq,q->e', k, w)[:, None, None]
                 *torch.einsum('eid,ejd->eij', gradients, gradients)
                 + torch.einsum('qi,eq,q,qj->eij', shape, reaction, w, shape))
    loads = area[:, None]*torch.einsum('qi,eq,q->ei', shape, forcing, w)
    part = partition_boundary(mesh, problem.boundary)
    mask = torch.zeros(len(mesh.nodes), dtype=torch.bool)
    mask[part.dirichlet_nodes] = True
    values = torch.zeros(len(mesh.nodes), dtype=torch.float64)
    values[mask] = torch.tensor(sample_scalar(problem.boundary.dirichlet,
                                             mesh.nodes[part.dirichlet_nodes], 'Dirichlet'))
    flux_load = torch.zeros_like(values)
    t, ew = interval_rule(quadrature_order)
    edge_shape = np.column_stack((1-t, t))
    flux_energy = 0.
    for edge in part.neumann_edges:
        ends = mesh.nodes[edge]
        tangent = ends[1]-ends[0]
        length = np.linalg.norm(tangent)
        normal = np.array([tangent[1], -tangent[0]])/length
        p = edge_shape @ ends
        q = sample_scalar(lambda p: problem.boundary.neumann(p, np.broadcast_to(normal, p.shape)), p, 'Neumann')
        flux_load[edge] += torch.tensor(length*(edge_shape.T @ (ew*q)))
        flux_energy += length*float(ew @ q**2)
    mass = torch.zeros_like(values).index_add(0, tri.flatten(), (area[:, None].expand(-1, 3)/3).flatten())
    # Boundary RMS uses physical edge measure, including non-affine g, rather
    # than a mesh-dependent count of prescribed vertices.
    from physgraph.fem.boundary import exterior_edges
    neumann = {tuple(sorted(e)) for e in part.neumann_edges}
    g2 = perimeter = 0.
    for edge in exterior_edges(mesh):
        if tuple(sorted(edge)) in neumann:
            continue
        ends = mesh.nodes[edge]
        length = np.linalg.norm(ends[1]-ends[0])
        g = sample_scalar(problem.boundary.dirichlet, edge_shape @ ends, 'Dirichlet')
        g2 += length*float(ew @ g**2)
        perimeter += length
    g2 /= perimeter
    volume = area.sum().item()
    mean_k = (area*(k @ w)).sum().item()/volume
    mean_c = (area*(reaction @ w)).sum().item()/volume
    f2 = (area*(forcing.square() @ w)).sum().item()
    scale = (mean_k+mean_c*volume)*g2 + volume*f2/mean_k + volume**.5*flux_energy/mean_k
    # Identically homogeneous data use an absolute energy objective.
    scale = scale if scale > 0 else 1.
    free = torch.where(~mask)[0]
    if not len(free):
        raise ValueError('physics training requires at least one free DOF')
    # Reject unanchored components even when energy factorization is disabled.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    arcs = mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    adjacency = coo_matrix((np.ones(len(arcs)), (arcs[:, 0], arcs[:, 1])), shape=(len(values), len(values)))
    count, components = connected_components(adjacency, directed=False)
    if len(np.unique(components[part.dirichlet_nodes])) != count:
        raise ValueError('each component needs a Dirichlet boundary')
    cholesky = None
    if len(free) <= energy_limit:
        # Allocate only the reduced matrix, with a strict free-DOF bound.
        mapping = torch.full((len(values),), -1, dtype=torch.long)
        mapping[free] = torch.arange(len(free))
        rows = mapping[tri[:, :, None].expand(-1, 3, 3)].flatten()
        cols = mapping[tri[:, None, :].expand(-1, 3, 3)].flatten()
        keep = (rows >= 0) & (cols >= 0)
        reduced = torch.zeros((len(free), len(free)), dtype=torch.float64)
        reduced.index_put_((rows[keep], cols[keep]), matrices.flatten()[keep], accumulate=True)
        cholesky = torch.linalg.cholesky(reduced)
    if not np.isfinite(scale) or not torch.isfinite(matrices).all() or not torch.isfinite(loads).all():
        raise ValueError('nonfinite weak operator or scale')
    return WeakForm(tri, matrices, loads, flux_load, mask, values, free, mass,
                    scale, volume/mean_k, cholesky)
