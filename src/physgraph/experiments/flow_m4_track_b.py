"""Small coarse-N1 engineering probe with independently solved fine fields."""
from time import perf_counter

import numpy as np

from physgraph.evaluation.flow_model_screen import ScreenChecks, score_screen
from physgraph.experiments.flow_m3_reference import frozen_settings
from physgraph.fem.flow_transfer import velocity_pressure_interpolators
from physgraph.fem.nonlinear_wake import PreparedWakeStep
from physgraph.fem.prepared_bdf2 import PreparedBDF2
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh


def coarse_probe(case, dt):
    setup_start = perf_counter()
    coarse, fine = (cylinder_flow_mesh(case,level) for level in (2,4))
    solver = PreparedWakeStep(coarse,case,dt,"N1")
    fine_space = taylor_hood_space(fine)
    monitor = ScreenChecks(fine_space,case)
    projector = PrescribedTraceVelocityProjection(monitor.ops,np.concatenate(list(monitor.fixed.values())))
    u_map,p_map = velocity_pressure_interpolators(solver.space,fine_space)
    prepared = perf_counter()
    coarse_outputs, observations = [], []
    advance_s = transfer_s = 0.
    for i in range(4):
        tick = perf_counter()
        row = solver.step(refresh_preconditioner=i==0)
        advance_s += perf_counter()-tick
        tick = perf_counter()
        u,p = solver.fields()
        u,p = u_map@u,p_map@p
        time = row["time"]
        for tag, ids in monitor.fixed.items():
            u[ids] = case.boundary_velocity[tag](fine_space.points[ids],time)
        u = projector.project(u)
        coarse_outputs.append((u,p))
        observations.append(monitor.check(u,p,time))
        transfer_s += perf_counter()-tick
    complete = perf_counter()-setup_start

    start = perf_counter()
    truth = PreparedBDF2(fine,case,dt)
    fine_outputs, fine_rows = [], []
    for i in range(4):
        truth.step()
        u,p = truth.fields()
        fine_outputs.append((u,p))
        fine_rows.append(monitor.check(u,p,(i+1)*dt))
    def stacked(pairs):
        return {key:np.stack([pair[j] for pair in pairs]) for j,key in enumerate(("velocity","pressure"))}
    comparison = score_screen(fine_space,case,stacked(coarse_outputs),stacked(fine_outputs),
                              observations,fine_rows,frozen_settings()[1])
    return dict(levels=[2,4],steps=4,setup_s=prepared-setup_start,
                advance_s=advance_s,transfer_s=transfer_s,complete_s=complete,
                independent_fine_s=perf_counter()-start,force_and_pressure=comparison,
                rows=observations,reference_rows=fine_rows)
