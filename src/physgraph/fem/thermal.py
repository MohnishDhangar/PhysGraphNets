"""Sparse backward Euler for P1 heat diffusion and advective transport."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from physgraph.fem.geometry import element_geometry
from physgraph.fem.quadrature import interval_rule, triangle_rule
from physgraph.fem.stokes import p2_basis
from physgraph.fem.stokes_boundary import facet_barycentric, stokes_facets
from physgraph.physics.thermal import sample_thermal


@dataclass(frozen=True)
class ThermalTrajectory:
    times: np.ndarray
    temperature: np.ndarray
    diagnostics: tuple
    setup_seconds: float
    advance_seconds: float
    factorizations: int


def thermal_times(dt, steps):
    if (isinstance(dt, (bool, np.bool_)) or not isinstance(dt, (int, float, np.number))
            or not np.isrealobj(dt) or not np.isfinite(dt) or dt <= 0
            or type(steps) is not int or steps < 1 or not np.isfinite(float(dt)*steps)):
        raise ValueError('require a positive finite timestep and a positive integer step count')
    return float(dt)*np.arange(steps+1)


def _p2_shape(bary):
    return p2_basis(bary, np.zeros((3, 2)))[0]


class FlowVelocity:
    """Piecewise-linear time sampling of native P2 flow coefficients."""
    def __init__(self, trajectory):
        self.space = trajectory.space
        self.times = np.asarray(trajectory.times, dtype=float)
        self.values = np.asarray(trajectory.velocity, dtype=float)
        if (self.times.ndim != 1 or not len(self.times) or not np.isfinite(self.times).all()
                or np.any(np.diff(self.times) <= 0)
                or self.values.shape != (len(self.times), len(self.space.points), 2)
                or not np.isfinite(self.values).all()):
            raise ValueError('invalid P2 velocity history')

    def coefficients(self, time):
        tolerance = 16*np.finfo(float).eps*max(1., abs(time))
        if not np.isfinite(time) or time < self.times[0]-tolerance or time > self.times[-1]+tolerance:
            raise ValueError('thermal time is outside the velocity trajectory')
        ix = min(int(np.searchsorted(self.times, time)), len(self.times)-1)
        if abs(time-self.times[ix]) <= tolerance:
            return self.values[ix]
        if ix > 0 and abs(time-self.times[ix-1]) <= tolerance:
            return self.values[ix-1]
        weight = (time-self.times[ix-1])/(self.times[ix]-self.times[ix-1])
        return (1-weight)*self.values[ix-1]+weight*self.values[ix]

    def require_mesh(self, mesh):
        source = self.space.mesh
        if any(not np.array_equal(getattr(source, key), getattr(mesh, key))
               for key in ('nodes', 'triangles', 'boundary', 'boundary_edges', 'boundary_edge_tags')):
            raise ValueError('P2 velocity requires the matching thermal mesh and node ordering')


class _ThermalAssembly:
    def __init__(self, mesh, problem, order):
        if order < 3:
            raise ValueError('thermal quadrature order must be at least 3 for P2 advection')
        bary, self.weights = triangle_rule(order)
        self.bary = bary
        self.problem = problem
        self.mesh = mesh
        self.cells = mesh.triangles
        geometry = [element_geometry(mesh.nodes[tri]) for tri in self.cells]
        self.areas = np.array([area for area, _ in geometry])
        self.gradients = np.stack([grad for _, grad in geometry])
        self.points = bary @ mesh.nodes[self.cells]
        self.rows = np.repeat(self.cells, 3, axis=1).ravel()
        self.cols = np.tile(self.cells, (1, 3)).ravel()
        reference_mass = (bary.T*self.weights) @ bary
        self.mass = self.matrix(problem.heat_capacity*self.areas[:, None, None]*reference_mass)
        stiffness = self.gradients @ self.gradients.transpose(0, 2, 1)
        self.diffusion = self.matrix(problem.conductivity*self.areas[:, None, None]*stiffness)
        self.facets = stokes_facets(mesh)
        self.tags = tuple(sorted({facet.tag for facet in self.facets}))
        if not (problem.dirichlet.keys() | problem.outward_flux.keys()) <= set(self.tags):
            raise ValueError('thermal boundary data contain unknown tags')
        self.tag_nodes = {
            tag: np.unique([v for facet in self.facets if facet.tag == tag for v in facet.vertices])
            for tag in problem.dirichlet
        }
        self.fixed = np.unique(np.concatenate(list(self.tag_nodes.values()))) if self.tag_nodes else np.empty(0, int)
        self.free = np.setdiff1d(np.arange(len(mesh.nodes)), self.fixed)
        edge_t, self.edge_weights = interval_rule(order)
        self.edge_shape = np.column_stack((1-edge_t, edge_t))
        self.edge_vertices = np.array([facet.vertices for facet in self.facets])
        self.edge_cells = np.array([facet.cell for facet in self.facets])
        self.edge_lengths = np.array([facet.length for facet in self.facets])
        self.normals = np.asarray([facet.normal for facet in self.facets])
        self.edge_points = self.edge_shape @ mesh.nodes[self.edge_vertices]
        self.edge_phi2 = np.stack([_p2_shape(facet_barycentric(facet, edge_t)) for facet in self.facets])
        self.volume_phi2 = _p2_shape(bary)
        verts = mesh.nodes[self.cells]
        self.h = np.linalg.norm(verts-np.roll(verts, 1, axis=1), axis=2).max(axis=1)

    def matrix(self, local):
        return coo_matrix((local.ravel(), (self.rows, self.cols)),
                          shape=(len(self.mesh.nodes),)*2).tocsr()

    def temperature_data(self, time):
        result = np.full(len(self.mesh.nodes), np.nan)
        for tag, nodes in self.tag_nodes.items():
            values = sample_thermal(self.problem.dirichlet[tag], self.mesh.nodes[nodes], time,
                                    name='prescribed temperature')
            shared = np.isfinite(result[nodes])
            if not np.allclose(result[nodes][shared], values[shared], atol=1e-12, rtol=0):
                raise ValueError('conflicting temperatures at a shared Dirichlet corner')
            result[nodes] = values
        return result[self.fixed]

    def load(self, time, streamline=None):
        p = self.problem
        source = sample_thermal(p.source, self.points.reshape(-1, 2), time, name='heat source')
        local = self.areas[:, None]*((source.reshape(self.points.shape[:2])*self.weights) @ self.bary)
        rhs = np.zeros(len(self.mesh.nodes))
        np.add.at(rhs, self.cells, local)
        source_total = float(rhs.sum())
        flux = {tag: 0. for tag in self.tags}
        for i, facet in enumerate(self.facets):
            callback = p.outward_flux.get(facet.tag)
            if callback is not None:
                points = self.edge_points[i]
                normals = np.broadcast_to(facet.normal, points.shape)
                q = sample_thermal(callback, points, normals, time, name='outward heat flux')
                weighted = facet.length*self.edge_weights*q
                rhs[self.edge_vertices[i]] -= weighted @ self.edge_shape
                flux[facet.tag] += float(weighted.sum())
        stabilization = np.zeros_like(rhs)
        if streamline is not None:
            local = self.areas[:, None]*(streamline @ source.reshape(*self.points.shape[:2], 1))[:, :, 0]
            np.add.at(stabilization, self.cells, local)
        return rhs, source_total, flux, stabilization

    def velocity(self, velocity, time):
        if isinstance(velocity, FlowVelocity):
            coeff = velocity.coefficients(time)[velocity.space.cells]
            return self.volume_phi2 @ coeff, self.edge_phi2 @ coeff[self.edge_cells]
        arrays = []
        for points in (self.points, self.edge_points):
            values = sample_thermal(velocity, points.reshape(-1, 2), time, name='velocity', components=2)
            arrays.append(values.reshape(points.shape))
        return arrays

    def transport(self, velocity):
        gradient_projection = velocity @ self.gradients.transpose(0, 2, 1)
        local = self.problem.heat_capacity*self.areas[:, None, None]*(
            (self.bary.T*self.weights) @ gradient_projection)
        return self.matrix(local)

    def supg(self, velocity, dt):
        """Element-interior strong residual, with zero P1 Laplacian for constant k."""
        capacity = self.problem.heat_capacity
        h = self.h[:, None]
        alpha = self.problem.conductivity/capacity
        speed_squared = np.sum(velocity**2, axis=-1)
        tau = 1/np.sqrt((2/dt)**2+4*speed_squared/h**2+(4*alpha/h**2)**2)
        derivatives = velocity @ self.gradients.transpose(0, 2, 1)
        streamline = derivatives.transpose(0, 2, 1)*(tau*self.weights)[:, None, :]
        measure = (capacity*self.areas)[:, None, None]
        return (self.matrix(measure*(streamline @ self.bary)),
                self.matrix(measure*(streamline @ derivatives)), streamline)

    def diagnostics(self, current, previous, prescribed, dt, advection, vel, edge_vel,
                    rhs, source, natural, stabilization):
        rate = self.mass @ ((current-previous)/dt)
        advective = advection @ current
        residual = rate+advective+self.diffusion@current-rhs+stabilization
        gradient = np.einsum('ci,cid->cd', current[self.cells], self.gradients)
        estimated = -self.problem.conductivity*self.edge_lengths*np.einsum(
            'ed,ed->e', gradient[self.edge_cells], self.normals)
        boundary_flux = {}
        advective_flux = {}
        edge_temp = current[self.edge_vertices] @ self.edge_shape.T
        velocity_normal = np.einsum('eqd,ed->eq', edge_vel, self.normals)
        edge_advective = self.problem.heat_capacity*self.edge_lengths*(
            (edge_temp*velocity_normal) @ self.edge_weights)
        edge_reaction = {tag: 0. for tag in self.tags}
        # Attribute shared-corner reactions by the incident Dirichlet edge lengths.
        contributions = {tag: np.zeros(len(current)) for tag in self.tag_nodes}
        for i, facet in enumerate(self.facets):
            if facet.tag in contributions:
                contributions[facet.tag][self.edge_vertices[i]] += facet.length
        if contributions:
            totals = sum(contributions.values())[self.fixed]
            for tag, measure in contributions.items():
                edge_reaction[tag] = float(-residual[self.fixed] @ (measure[self.fixed]/totals))
        for tag in self.tags:
            mask = np.array([facet.tag == tag for facet in self.facets])
            boundary_flux[tag] = float(estimated[mask].sum())
            advective_flux[tag] = float(edge_advective[mask].sum())
        accumulation = float(rate.sum())
        volume_advection = float(advective.sum())
        net_advective = float(edge_advective.sum())
        peclet = (np.linalg.norm(vel, axis=-1).max(axis=1)*self.h
                  *self.problem.heat_capacity/(2*self.problem.conductivity))
        return dict(min_temperature=float(current.min()), max_temperature=float(current.max()),
                    prescribed_error=float(np.max(np.abs(current[self.fixed]-prescribed), initial=0.)),
                    free_residual=float(np.max(np.abs(residual[self.free]), initial=0.)),
                    heat=float((self.mass @ current).sum()), accumulation=accumulation, source=source,
                    advective_volume=volume_advection, outward_advective=advective_flux,
                    transport_form_difference=net_advective-volume_advection,
                    outward_conductive_gradient=boundary_flux, outward_conductive_prescribed=natural,
                    outward_dirichlet_reaction=edge_reaction,
                    heat_balance_defect=accumulation+volume_advection+sum(natural.values())+
                    sum(edge_reaction.values())-source,
                    peclet_p50=float(np.median(peclet)), peclet_max=float(peclet.max()))


def solve_thermal(mesh, problem, *, dt, steps, velocity=None, quadrature_order=4, supg=False):
    """Advance heat on a fixed mesh. Passing no velocity gives pure diffusion."""
    if type(supg) is not bool or (supg and velocity is None):
        raise ValueError('SUPG requires an advective velocity and a boolean option')
    start = perf_counter()
    times = thermal_times(dt, steps)
    if isinstance(velocity, FlowVelocity):
        velocity.require_mesh(mesh)
        velocity.coefficients(times[-1])
        velocity.coefficients(times[0])
    elif velocity is not None and not callable(velocity):
        raise ValueError('velocity must be callable or a P2 velocity history')
    assembly = _ThermalAssembly(mesh, problem, quadrature_order)
    fixed, free = assembly.fixed, assembly.free
    fields = np.empty((len(times), len(mesh.nodes)))
    fields[0] = sample_thermal(problem.initial, mesh.nodes, name='initial temperature')
    values0 = assembly.temperature_data(0.)
    if not np.allclose(fields[0, fixed], values0, rtol=0., atol=1e-12):
        raise ValueError('initial temperature conflicts with the Dirichlet trace')
    fields[0, fixed] = values0
    static = assembly.mass/dt+assembly.diffusion
    advection = 0*assembly.diffusion
    vel = np.zeros_like(assembly.points)
    edge_vel = np.zeros_like(assembly.edge_points)
    factor, previous_matrix = None, None
    count = 0
    diagnostic = []
    setup = perf_counter()-start
    start = perf_counter()
    for i, time in enumerate(times[1:], 1):
        previous = fields[i-1]
        current = fields[i]
        if velocity is not None:
            vel, edge_vel = assembly.velocity(velocity, time)
            advection = assembly.transport(vel)
        matrix = static+advection
        streamline = None
        if supg:
            supg_mass, supg_transport, streamline = assembly.supg(vel, dt)
            matrix += supg_mass/dt+supg_transport
        rhs, source, natural, stabilization = assembly.load(time, streamline)
        prescribed = assembly.temperature_data(time)
        current[fixed] = prescribed
        if len(free):
            reduced = matrix[free][:, free].tocsc()
            if previous_matrix is None or (reduced != previous_matrix).nnz:
                factor = splu(reduced)
                previous_matrix = reduced
                count += 1
            full_rhs = rhs+assembly.mass@(previous/dt)
            if supg:
                full_rhs += supg_mass@(previous/dt)+stabilization
            current[free] = factor.solve(full_rhs[free]-matrix[free][:, fixed]@prescribed)
        if not np.isfinite(current).all():
            raise RuntimeError('thermal solve produced nonfinite temperatures')
        if supg:
            stabilization = supg_mass@((current-previous)/dt)+supg_transport@current-stabilization
        diagnostic.append(assembly.diagnostics(
            current, previous, prescribed, dt, advection, vel, edge_vel, rhs, source, natural, stabilization))
    return ThermalTrajectory(times, fields, tuple(diagnostic), setup, perf_counter()-start, count)
