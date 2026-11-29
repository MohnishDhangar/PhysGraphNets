"""Per-frame native FE errors, increments, and pressure-datum diagnostics."""
import numpy as np

from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.fem.flow_transfer import fe_error, field_mass
from physgraph.fem.geometry import element_geometry


class FrameAudit:
    def __init__(self, space, case):
        self.monitor = ScreenChecks(space, case)
        self.mass_u, self.mass_p = (field_mass(space, d) for d in (2, 1))
        areas, gradients = zip(*(element_geometry(xy) for xy in space.mesh.nodes[space.mesh.triangles]))
        self.areas = np.asarray(areas)
        self.gradients = np.asarray(gradients)
        self.outlet = np.unique(space.mesh.boundary_edges[space.mesh.boundary_edge_tags == "right"])
        self.inlet = np.unique(space.mesh.boundary_edges[space.mesh.boundary_edge_tags == "left"])

    def weak_vector(self, velocity):
        ops = self.monitor.ops
        return (ops.divergence @ velocity.T.ravel()) / np.sqrt(ops.pressure_integrals)

    def velocity_norm(self, velocity):
        return fe_error(self.mass_u, velocity, np.zeros_like(velocity))["l2"]

    def pressure_profile(self, pressure):
        if pressure is None:
            return None
        ops = self.monitor.ops
        grad = np.einsum("ei,eij->ej", pressure[ops.space.mesh.triangles], self.gradients)
        probes = [float(w @ pressure[idx]) for idx, w in self.monitor.probes]
        return dict(mean=float(ops.pressure_integrals @ pressure / ops.pressure_integrals.sum()),
                    gradient_l2=float(np.linalg.norm(np.sqrt(self.areas)[:, None]*grad)),
                    inlet_range=[float(np.min(pressure[self.inlet])), float(np.max(pressure[self.inlet]))],
                    outlet_range=[float(np.min(pressure[self.outlet])), float(np.max(pressure[self.outlet]))],
                    front=probes[0], rear=probes[1], difference=probes[0]-probes[1])

    def frame(self, time, u, p, target_u, target_p, *, previous=None, target_previous=None):
        # The zero pressure placeholder is used only to get pressure-independent
        # velocity diagnostics. All physical pressure/force values stay absent.
        space = self.monitor.space
        rows = self.monitor.check(u, np.zeros(len(space.mesh.nodes)) if p is None else p, time)
        if p is None:
            for key in ("drag", "lift", "pressure_difference"):
                rows[key] = None
        rows["velocity_error"] = fe_error(self.mass_u, u, target_u)
        rows["velocity_norm"] = self.velocity_norm(u)
        rows["pressure_error"] = None
        rows["pressure_profile"] = self.pressure_profile(p)
        if p is not None and target_p is not None:
            rows["pressure_error"] = fe_error(self.mass_p, p, target_p)
            reference = self.monitor.check(target_u, target_p, time)
            rows["observable_delta"] = {k: rows[k]-reference[k] for k in ("lift", "drag", "pressure_difference")}
            probe = self.pressure_profile(target_p)
            rows["pressure_probe_delta"] = {k: rows["pressure_profile"][k]-probe[k] for k in ("front", "rear")}
        if previous is not None:
            update, exact = u-previous, target_u-target_previous
            a, b = self.weak_vector(previous), self.weak_vector(update)
            norms = np.linalg.norm(a)*np.linalg.norm(b)
            rows["increment"] = dict(fe_error=fe_error(self.mass_u, update, exact),
                                     predicted_l2=self.velocity_norm(update),
                                     reference_l2=self.velocity_norm(exact),
                                     weak_divergence=float(np.linalg.norm(b)),
                                     reference_weak_divergence=float(np.linalg.norm(self.weak_vector(exact))),
                                     cosine_to_previous_residual=float(a @ b/norms) if norms else None)
        return rows
