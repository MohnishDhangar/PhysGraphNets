"""Monolithic sparse CPU backward Euler for P2/P1/P1 Boussinesq flow."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix, hstack, vstack
from scipy.sparse.linalg import spsolve

from physgraph.fem.flow_operators import FlowOperators
from physgraph.fem.navier_stokes import FlowTrajectory
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.thermal import ThermalTrajectory, _ThermalAssembly, thermal_times
from physgraph.physics.thermal import sample_thermal


@dataclass(frozen=True)
class BoussinesqTrajectory:
    flow: FlowTrajectory
    thermal: ThermalTrajectory


class _CoupledOperators:
    def __init__(self, mesh, problem, dt, order):
        self.heat = _ThermalAssembly(mesh, problem.thermal, order)
        self.flow = FlowOperators(taylor_hood_space(mesh), problem.viscosity, order)
        nv, nt = self.flow.nv, self.flow.np
        self.split = 2*nv+nt+1
        self.base_flow = self.flow.saddle(self.flow.mass/dt+self.flow.viscous, True)
        self.base_heat = self.heat.mass/dt+self.heat.diffusion
        mixed = np.einsum('cq,qi,qj->cij', self.flow.weights, self.flow.basis, self.heat.bary)
        row = np.repeat(self.flow.space.cells, 3, axis=1).ravel()
        col = np.tile(mesh.triangles, (1, 6)).ravel()
        matrix = coo_matrix((mixed.ravel(), (row, col)), shape=(nv, nt)).tocsr()
        lift = -problem.buoyancy*matrix
        self.buoyancy_block = vstack((csr_matrix((nv, nt)), lift, csr_matrix((nt+1, nt))), format='csr')
        self.mixed_local = mixed.transpose(0, 2, 1)
        self.cross_rows = np.repeat(mesh.triangles, 6, axis=1).ravel()
        self.cross_cols = np.tile(self.flow.space.cells, (1, 3)).ravel()
        self.dt = dt
        self.problem = problem

    def velocity_quadrature(self, velocity):
        cells = velocity.reshape(2, self.flow.nv).T[self.flow.space.cells]
        return self.flow.basis @ cells, self.heat.edge_phi2 @ cells[self.heat.edge_cells]

    def buoyant_force(self, temperature):
        return -(self.buoyancy_block @ (temperature-self.problem.reference_temperature))[:2*self.flow.nv]

    def residual(self, state, flow_rhs, heat_rhs, *, jacobian=False):
        f, h = self.flow, self.heat
        flow_state, temperature = state[:self.split], state[self.split:]
        velocity = flow_state[:2*f.nv]
        values = self.flow.basis @ velocity.reshape(2, f.nv).T[f.space.cells]
        advection = h.transport(values)
        convection = f.convection(velocity, jacobian=jacobian)
        if jacobian:
            convection, convection_jacobian = convection
        momentum = (self.base_flow @ flow_state-flow_rhs
                    +self.buoyancy_block @ (temperature-self.problem.reference_temperature))
        momentum[:2*f.nv] += convection
        heat_matrix = self.base_heat+advection
        answer = np.r_[momentum, heat_matrix@temperature-heat_rhs]
        if not jacobian:
            return answer
        gradient = np.einsum('ci,cid->cd', temperature[h.cells], h.gradients)
        nt = len(temperature)
        heat_velocity = []
        for component in range(2):
            local = self.problem.thermal.heat_capacity*self.mixed_local*gradient[:, component, None, None]
            heat_velocity.append(coo_matrix((local.ravel(), (self.cross_rows, self.cross_cols)),
                                           shape=(nt, f.nv)).tocsr())
        heat_flow = hstack((*heat_velocity, csr_matrix((nt, nt+1))), format='csr')
        flow_flow = f.saddle(f.mass/self.dt+f.viscous+convection_jacobian, True)
        return answer, bmat([[flow_flow, self.buoyancy_block], [heat_flow, heat_matrix]], format='csr')


def _initial_flow(operators):
    f, problem = operators.flow, operators.problem
    nodes = np.flatnonzero(f.space.boundary)
    fixed = np.r_[nodes, nodes+f.nv]
    free = np.setdiff1d(np.arange(operators.split), fixed)
    points = f.space.points[nodes]
    initial = sample_thermal(problem.initial_velocity, points, name='initial velocity', components=2)
    prescribed = sample_thermal(problem.boundary_velocity, points, 0., name='velocity trace', components=2)
    if not np.allclose(initial, prescribed, rtol=1e-11, atol=1e-12):
        raise ValueError('initial velocity conflicts with the boundary trace')
    projection = f.saddle(f.mass, True)
    state = np.zeros(operators.split)
    state[fixed] = prescribed.T.ravel()
    _check_flux(f, state[:2*f.nv])
    load = np.r_[f.volume_load(problem.initial_velocity), np.zeros(f.np+1)]
    lifted = (load-projection@state)[free]
    state[free] = spsolve(projection[free][:, free], lifted)
    residual = float(np.linalg.norm((projection@state-load)[free])/max(np.linalg.norm(lifted), 1.))
    if not np.isfinite(state).all() or residual > 1e-10:
        raise RuntimeError('initial Boussinesq velocity projection failed')
    state[2*f.nv:] = 0.
    return state, fixed, points, residual


def _check_flux(operators, velocity):
    flux = float(np.sum(operators.divergence@velocity))
    if abs(flux) > 1e-11*max(1., np.linalg.norm(velocity)):
        raise ValueError('velocity trace has incompatible integrated flux')


def _newton(operators, state, free, flow_rhs, heat_rhs, max_iterations, tolerance):
    scale = np.maximum(1., np.array([
        np.linalg.norm(flow_rhs[free[free < operators.split]]),
        np.linalg.norm(heat_rhs[free[free >= operators.split]-operators.split]),
    ]))
    split = np.searchsorted(free, operators.split)

    def norm(residual):
        left, right = np.split(residual[free], [split])
        return max(np.linalg.norm(left)/scale[0], np.linalg.norm(right)/scale[1])

    for iteration in range(max_iterations+1):
        residual = operators.residual(state, flow_rhs, heat_rhs)
        error = norm(residual)
        if error <= tolerance:
            return state, residual, iteration, float(error)
        if iteration == max_iterations:
            raise RuntimeError(f'coupled Newton residual {error:.3e} exceeds tolerance')
        _, jacobian = operators.residual(state, flow_rhs, heat_rhs, jacobian=True)
        update = spsolve(jacobian[free][:, free], -residual[free])
        if not np.isfinite(update).all():
            raise RuntimeError('coupled Newton update is nonfinite')
        for backtrack in range(13):
            step = .5**backtrack
            candidate = state.copy()
            candidate[free] += step*update
            trial = norm(operators.residual(candidate, flow_rhs, heat_rhs))
            if np.isfinite(trial) and (trial <= (1-1e-4*step)*error or trial <= tolerance):
                state = candidate
                break
        else:
            raise RuntimeError('coupled Newton line search failed')


def solve_boussinesq(mesh, problem, *, dt, steps, quadrature_order=7,
                     newton_tolerance=1e-12, max_iterations=15):
    """Solve momentum, weak incompressibility and thermal transport at the same time."""
    times = thermal_times(dt, steps)
    if (type(max_iterations) is not int or max_iterations < 1
            or not np.isfinite(newton_tolerance) or not 0 < newton_tolerance <= 1e-8):
        raise ValueError('invalid Newton controls')
    started = perf_counter()
    ops = _CoupledOperators(mesh, problem, dt, quadrature_order)
    heat, flow = ops.heat, ops.flow
    initial, velocity_fixed, points, projection = _initial_flow(ops)
    nv = flow.nv
    temp = sample_thermal(problem.thermal.initial, mesh.nodes, name='initial temperature').copy()
    g0 = heat.temperature_data(0.)
    if not np.allclose(temp[heat.fixed], g0, rtol=0., atol=1e-12):
        raise ValueError('initial temperature conflicts with the Dirichlet trace')
    temp[heat.fixed] = g0
    state = np.r_[initial, temp]
    fixed = np.r_[velocity_fixed, ops.split+heat.fixed]
    free = np.setdiff1d(np.arange(len(state)), fixed)
    velocities, temperatures = [initial[:2*nv].reshape(2, nv).T.copy()], [temp.copy()]
    pressures, reactions, flow_diagnostics, heat_diagnostics = [], [], [], []
    setup = perf_counter()-started
    started = perf_counter()
    for step, time in enumerate(times[1:], 1):
        previous_u, previous_t = state[:2*nv].copy(), state[ops.split:].copy()
        g = sample_thermal(problem.boundary_velocity, points, time, name='velocity trace', components=2)
        prescribed = heat.temperature_data(time)
        trace = np.zeros(2*nv)
        trace[velocity_fixed] = g.T.ravel()
        _check_flux(flow, trace)
        state[fixed] = np.r_[g.T.ravel(), prescribed]
        body = flow.volume_load(lambda x: problem.forcing(x, time))
        flow_rhs = np.r_[body+flow.mass@(previous_u/dt), np.zeros(flow.np+1)]
        load, source, natural, stabilization = heat.load(time)
        heat_rhs = load+heat.mass@(previous_t/dt)
        try:
            state, residual, iterations, error = _newton(
                ops, state, free, flow_rhs, heat_rhs, max_iterations, newton_tolerance)
        except RuntimeError as exc:
            raise RuntimeError(f'Boussinesq step {step}, t={time}: {exc}') from exc
        u, p, t = state[:2*nv], state[2*nv:ops.split-1], state[ops.split:]
        reaction = residual[:2*nv].reshape(2, nv).T.copy()
        buoyant = ops.buoyant_force(t)
        body_total = (body+buoyant).reshape(2, nv).sum(axis=1)
        inertial = flow.mass@((u-previous_u)/dt)+flow.convection(u)
        inertial_total = inertial.reshape(2, nv).sum(axis=1)
        net = flow.divergence@u
        flow_diagnostics.append(dict(step=step, time=float(time), method='be',
            relative_residual=error, newton_iterations=iterations,
            max_boundary_error=float(np.max(np.abs(u[velocity_fixed]-g.T.ravel()))),
            weak_divergence_residual=float(np.linalg.norm(net)), boundary_flux=-float(net.sum()),
            pressure_mean=float(flow.pressure_integrals@p/flow.pressure_integrals.sum()),
            pressure_constraint='mean_zero', gauge_multiplier=float(state[ops.split-1]),
            body_force=body_total.tolist(), inertial_force=inertial_total.tolist(),
            buoyancy_load_norm=float(np.linalg.norm(buoyant)),
            algebraic_force_balance=float(np.linalg.norm(body_total+reaction.sum(axis=0)-inertial_total))))
        vel, edge_vel = ops.velocity_quadrature(u)
        heat_diagnostics.append(heat.diagnostics(t, previous_t, prescribed, dt, heat.transport(vel),
                                                vel, edge_vel, load, source, natural, stabilization))
        velocities.append(u.reshape(2, nv).T.copy())
        pressures.append(p.copy())
        temperatures.append(t.copy())
        reactions.append(reaction)
    flow_result = FlowTrajectory(flow.space, times, np.array(velocities), np.array(pressures),
        np.array(reactions), flow_diagnostics, dict(projection_residual=projection), problem.viscosity,
        None, 'be')
    # The scalar heat factorization counter is zero because Newton factors the coupled matrix.
    thermal = ThermalTrajectory(times, np.array(temperatures), tuple(heat_diagnostics),
                                setup, perf_counter()-started, 0)
    return BoussinesqTrajectory(flow_result, thermal)
