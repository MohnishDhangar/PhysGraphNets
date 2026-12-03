"""Geometry-only qualification for frozen DFG and proposed NACA meshes."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from physgraph.experiments.flow_m4_workload import geometry, geometry_record, load_protocol
from physgraph.fem.stokes import taylor_hood_space
from physgraph.mesh.airfoil import airfoil_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def airfoil_geometry(protocol, parameters, angle):
    """Positive angle of attack rotates the leading edge toward global +y."""
    mesh = airfoil_mesh(**parameters, chord=protocol['chord'], thickness=protocol['thickness_ratio'],
                        farfield_radius=protocol['farfield_radius_chords']*protocol['chord'],
                        rotation_degrees=-angle)
    tags = mesh.boundary_edge_tags.astype('U20')
    outer = tags == 'farfield'
    direction = mesh.nodes[mesh.boundary_edges[outer,1]]-mesh.nodes[mesh.boundary_edges[outer,0]]
    tags[outer] = np.where(direction[:,1] < 0., 'upstream', 'downstream')
    return replace(mesh, boundary_edge_tags=tags)


def preflight(protocol):
    frozen, digest = load_protocol()
    case = CylinderFlowCase()
    cylinders = {}
    for name, level in [('L8',8), ('L16',16), ('L32',32), ('R1',16), ('R2',16)]:
        mesh = name if name in frozen['remeshes'] else 'original'
        grid = geometry(dict(level=level, mesh=mesh, dt=.005, steps=1600), frozen)
        cylinders[name] = geometry_record(grid)
        if name == 'L16':
            original = grid.mesh
        elif name in frozen['remeshes']:
            actual, expected = (m.nodes[m.boundary_edges] for m in (grid.mesh, original))
            if (not np.array_equal(actual, expected) or not np.array_equal(grid.mesh.boundary_edge_tags,
                                                                          original.boundary_edge_tags)):
                raise ValueError('remesh changes the physical boundary polygon or tags')
    rows = []
    for params in protocol['candidate_meshes']:
        for angle in protocol['angles_of_attack_deg']:
            mesh = airfoil_geometry(protocol, params, angle)
            record = geometry_record(SimpleNamespace(mesh=mesh, space=taylor_hood_space(mesh), case=case))
            quality = record['mesh_quality']
            edges = mesh.nodes[mesh.boundary_edges]
            body = np.char.startswith(mesh.boundary_edge_tags, 'airfoil_')
            vertices = np.unique(mesh.boundary_edges[body].ravel())
            body_cells = np.isin(mesh.triangles, vertices)
            connected = mesh.triangles[np.any(body_cells, axis=1)]
            adjacent = np.setdiff1d(connected.ravel(), vertices)
            body_edge = np.linalg.norm(edges[body,1]-edges[body,0], axis=1)
            acceptance = protocol['mesh_acceptance']
            rows.append(dict(angle=angle, parameters=params, **record,
                             body_edge_min=float(body_edge.min()), body_edge_max=float(body_edge.max()),
                             first_layer_vertices=len(adjacent),
                             accepted=all(quality[key]>=acceptance[key]
                                          for key in ('min_angle_degrees','min_scaled_quality'))))
    return dict(dfg_protocol_sha256=digest, cylinders=cylinders, airfoil=rows)


def airfoil_smoke(protocol, angle, steps=2):
    """Advance a small from-rest airfoil, with solver and load diagnostics."""
    from time import perf_counter

    from physgraph.evaluation.airfoil_flow import airfoil_loads
    from physgraph.fem.nonlinear_wake import PreparedWakeStep
    from physgraph.physics.airfoil import RampedAirfoilFlow

    if steps not in (1,2) or angle not in protocol['angles_of_attack_deg']:
        raise ValueError('unsupported short airfoil smoke')
    tick = perf_counter()
    mesh = airfoil_geometry(protocol, protocol['candidate_meshes'][0], angle)
    # PreparedWakeStep uses the internal tag 'right' for any single natural outlet.
    tags = mesh.boundary_edge_tags.copy()
    tags[tags == 'downstream'] = 'right'
    mesh = replace(mesh, boundary_edge_tags=tags)
    speed = protocol['peak_freestream_speed']
    chord = protocol['chord']
    case = RampedAirfoilFlow(protocol['kinematic_viscosity'], speed, protocol['ramp_time_chord_units']*chord/speed)
    dt = max(protocol['time_steps_chord_units'])*chord/speed
    solver = PreparedWakeStep(mesh, case, dt, 'Nstar')
    initial_u, initial_p = solver.fields()
    if initial_p is not None or np.any(initial_u):
        raise ValueError('unexpected prescribed initial airfoil state')
    rows = [solver.step(refresh_preconditioner=i==0) for i in range(steps)]
    velocity, pressure = solver.fields()
    theta = np.deg2rad(-angle)
    quarter_chord = -.25*chord*np.array([np.cos(theta), np.sin(theta)])
    force = airfoil_loads(solver.space, velocity, pressure, chord=chord, density=protocol['density'],
                          viscosity=case.viscosity, freestream=speed, quarter_chord=quarter_chord)
    return dict(case_id=protocol['case_id'], angle_deg=angle, steps=rows, final_loads=force,
                wall_s=perf_counter()-tick, mesh=geometry_record(SimpleNamespace(mesh=mesh, space=solver.space)))
