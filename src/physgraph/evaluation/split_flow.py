"""Prepared physical and momentum-defect diagnostics for the split scheme."""
import numpy as np

from physgraph.evaluation.cylinder_flow import pressure_probe_weights


class SplitCylinderDiagnostics:
    def __init__(self, solver, case, *, monolithic=False):
        import ufl
        from dolfinx import fem

        self.solver, self.case = solver, case
        dx, ds, normal = solver.dx, solver.ds, solver.normal
        u, p = solver.velocity, solver.pressure
        traction = ufl.dot(solver.viscosity*ufl.grad(u)-p*ufl.Identity(2), normal)
        cylinder = solver.tags['cylinder']
        self.surface = [solver.form(-traction[i]*ds(cylinder)) for i in range(2)]
        self.fluxes = {tag: solver.form(ufl.dot(u, normal)*ds(index))
                       for tag, index in solver.tags.items()}
        V = u.function_space
        mesh = solver.space.mesh
        from dolfinx import mesh as dxmesh
        facets = dxmesh.exterior_facet_indices(solver.domain.topology)
        obstacle = solver.velocity_to_native[
            fem.locate_dofs_topological(V, 1, facets[solver.facet_names == 'cylinder'])]
        mask = np.isin(solver.velocity_to_native, obstacle)
        self.obstacle = obstacle
        extension = fem.Function(V)
        extension.x.array.reshape(-1, 2)[mask, :] = 1.
        # Evaluate before shifting the two velocity histories.
        rate = (u-solver.history[0]*solver.previous-solver.history[1]*solver.older)/solver.scale
        w = u if monolithic else solver.convecting_velocity
        advected = u if monolithic or solver.use_oseen else w
        inertia = rate+ufl.dot(ufl.grad(advected), w)-solver.force
        self.defect = [
            solver.form(-(inertia[i]*extension[i]+solver.viscosity*ufl.inner(ufl.grad(u[i]),
                         ufl.grad(extension[i]))-p*extension[i].dx(i))*dx) for i in range(2)]
        self.momentum = [solver.form(inertia[i]*dx) for i in range(2)]
        self.boundary_traction = [solver.form(traction[i]*ds) for i in range(2)]
        x, y = case.center
        self.probes = pressure_probe_weights(mesh, np.array([[x-case.radius, y], [x+case.radius, y]]))
        self.integral = fem.assemble_scalar
        self.monolithic = monolithic

    def measure(self, velocity, pressure):
        surface = np.array([self.integral(form) for form in self.surface])/self.case.force_scale
        defect = np.array([self.integral(form) for form in self.defect])/self.case.force_scale
        momentum = [self.integral(form) for form in self.momentum]
        traction = [self.integral(form) for form in self.boundary_traction]
        flux = {tag: float(self.integral(form)) for tag, form in self.fluxes.items()}
        front, rear = (float(weights @ pressure[indices]) for indices, weights in self.probes)
        force = defect if self.monolithic else surface
        return dict(drag=float(force[0]), lift=float(force[1]),
                    surface_drag=float(surface[0]), surface_lift=float(surface[1]),
                    defect_drag=float(defect[0]), defect_lift=float(defect[1]),
                    pressure_difference=front-rear, inlet_flux=flux['left'], outlet_flux=flux['right'],
                    net_flux=sum(flux.values()), max_obstacle_speed=float(np.max(np.abs(velocity[self.obstacle]))),
                    reconstructed_momentum_defect=float(np.linalg.norm(np.subtract(momentum, traction))),
                    load_kind='laplacian_conormal')
