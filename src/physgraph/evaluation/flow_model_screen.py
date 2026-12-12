"""Prepared FE gates for the common full-field cylinder workload."""
import numpy as np

from physgraph.evaluation.cylinder_flow import pressure_probe_weights, published_comparison
from physgraph.fem.flow_operators import FlowOperators
from physgraph.fem.flow_transfer import field_mass
from physgraph.fem.geometry import element_geometry
from physgraph.fem.quadrature import interval_rule
from physgraph.fem.stokes import p2_basis
from physgraph.fem.stokes_boundary import facet_barycentric, stokes_facets


class ScreenChecks:
    def __init__(self, space, case):
        self.case, self.space = case, space
        self.ops = FlowOperators(space, case.viscosity, quadrature_order=4, viscous_form='laplacian')
        self.traction_u = np.zeros(len(space.points))
        self.traction_p = np.zeros((len(space.mesh.nodes), 2))
        self.flux = np.zeros_like(space.points)
        self.fixed = {}
        x, y = case.center
        self.probes = pressure_probe_weights(space.mesh, np.array([[x-case.radius, y], [x+case.radius, y]]))
        q, w = interval_rule(2)
        for facet in stokes_facets(space.mesh):
            tri, dofs = space.mesh.triangles[facet.cell], space.cells[facet.cell]
            bary = facet_barycentric(facet, q)
            _, gradients = element_geometry(space.mesh.nodes[tri])
            phi, grad = p2_basis(bary, gradients)
            self.flux[dofs] += (w@phi)[:, None]*facet.length*facet.normal
            if facet.tag != 'right':
                self.fixed.setdefault(facet.tag, set()).update(
                    dofs[np.any(np.abs(phi) > 1e-14, axis=0)].tolist())
            if facet.tag == 'cylinder':
                self.traction_u[dofs] -= (w@(grad@facet.normal))*facet.length*case.viscosity
                self.traction_p[tri] += (w@bary)[:, None]*facet.length*facet.normal
        self.fixed = {tag: np.array(sorted(indices)) for tag, indices in self.fixed.items()}

    def check(self, u, p, time):
        body = (self.traction_u@u+p@self.traction_p)/self.case.force_scale
        front, rear = (float(w@p[idx]) for idx, w in self.probes)
        divergence = self.ops.divergence@u.T.ravel()
        prescribed = max(float(np.abs(u[idx]-self.case.boundary_velocity[tag](self.space.points[idx], time)).max())
                         for tag, idx in self.fixed.items())
        return dict(time=float(time), drag=float(body[0]), lift=float(body[1]), pressure_difference=front-rear,
                    net_flux=float(np.sum(self.flux*u)), boundary_error=prescribed,
                    weak_divergence=float(np.sqrt(np.sum(divergence**2/self.ops.pressure_integrals))))


def score_screen(space, case, prediction, truth, diagnostics, reference_diagnostics, config):
    """Evaluate full output at identical times using independent archived FEM."""
    field_errors = {}
    for name, degree in (('velocity', 2), ('pressure', 1)):
        mass = field_mass(space, degree)
        actual, reference = prediction[name], truth[name]
        delta = actual-reference
        squared_error = sum(np.sum(a*(mass@a)) for a in delta)
        squared_norm = sum(np.sum(a*(mass@a)) for a in reference)
        field_errors[name] = float(np.sqrt(squared_error/squared_norm))
    published = published_comparison({}, case, 0.)['reference']
    scales = dict(drag=published['max_drag'], lift=published['max_lift'],
                  pressure_difference=abs(published['final_pressure_difference']))
    observable_errors = {name: float(np.sqrt(np.mean([
        ((a[name]-b[name])/scale)**2 for a, b in zip(diagnostics, reference_diagnostics, strict=True)])))
        for name, scale in scales.items()}
    maxima = {key: max(abs(row[key]) for row in diagnostics)
              for key in ('boundary_error', 'net_flux', 'weak_divergence')}
    checks = dict(fields=max(field_errors.values()) <= config['field_error_limit'],
                  observables=max(observable_errors.values()) <= config['observable_error_limit'],
                  boundary=maxima['boundary_error'] <= config['max_boundary_error'],
                  flux=maxima['net_flux'] <= config['max_flux'],
                  divergence=maxima['weak_divergence'] <= config['max_weak_divergence'])
    return dict(fields=field_errors, observables=observable_errors, maxima=maxima, checks=checks,
                accuracy_passed=all(checks.values()))
