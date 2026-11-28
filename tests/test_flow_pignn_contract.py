"""CPU-only flow data contract and held-out mesh splits."""
from dataclasses import replace

import numpy as np
import pytest

from physgraph.core.types import Mesh2D
from physgraph.datasets.flow_pignn import FlowMeshSample, FlowState, FlowTrajectory, split_manifest
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def sample(level=2, name="shape-a", mesh=None):
    case = CylinderFlowCase()
    return FlowMeshSample(cylinder_flow_mesh(case, level) if mesh is None else mesh,
                          physical_id=name, length=case.height, speed=case.peak_speed,
                          viscosity=case.viscosity, boundary_velocity=case.boundary_velocity)


def trajectory(mesh, amplitude=0.):
    states = []
    for t in (0., .02, .04, .06):
        u = mesh.trace(t)
        u[~mesh.fixed] = amplitude*t
        p = None if not t else np.where(mesh.outlet, 0., amplitude*t)*np.ones(mesh.np)
        states.append(FlowState(t, u, p, "zero_outlet"))
    return FlowTrajectory(mesh, tuple(states), "fixture")


def test_native_shapes_initial_availability_and_pressure_datum():
    mesh = sample()
    assert mesh.quality["holes"] == 1 and mesh.nu > mesh.np
    assert mesh.quality["min_area"] > 0
    traj = trajectory(mesh)
    assert traj.frames[0].pressure is None
    assert np.max(mesh.trace(.04)) > np.max(mesh.trace(.02)) > 0
    solved = traj.frames[1]
    with pytest.raises(ValueError, match="native P1"):
        mesh.validate(replace(solved, pressure=np.zeros(mesh.nu)))
    with pytest.raises(ValueError, match="missing solved"):
        mesh.validate(replace(solved, pressure=None))
    with pytest.raises(ValueError, match="outlet"):
        mesh.validate(replace(solved, pressure=np.ones(mesh.np)))
    mesh.validate(replace(solved, pressure=np.ones(mesh.np), pressure_datum="natural_traction"))
    with pytest.raises(ValueError, match="increasing"):
        FlowTrajectory(mesh, (solved, solved), "fixture")


def test_bad_tags_orientation_and_disconnected_mesh():
    mesh = cylinder_flow_mesh(CylinderFlowCase(), 2)
    with pytest.raises(ValueError, match="unsupported boundary"):
        sample(mesh=replace(mesh, boundary_edge_tags=np.full(len(mesh.boundary_edges), "unknown")))
    with pytest.raises(ValueError, match="oriented"):
        sample(mesh=replace(mesh, triangles=mesh.triangles[:, ::-1]))
    with pytest.raises(ValueError, match="connected"):
        sample(mesh=Mesh2D(np.vstack((mesh.nodes, mesh.nodes+[3., 0.])),
                           np.vstack((mesh.triangles, mesh.triangles+len(mesh.nodes))),
                           np.tile(mesh.boundary, 2)))


def test_whole_identity_split_and_known_geometry_new_mesh():
    train = trajectory(sample())
    same_shape = trajectory(sample(3))
    validation = trajectory(sample(name="shape-b"))
    test = trajectory(sample(name="shape-c"))
    split = split_manifest([train], [validation], [same_shape], [test])
    assert split["groups"]["known_geometry_remesh"][0]["mesh_id"] != train.mesh.mesh_id
    assert split["groups"]["held_out"][0]["pressure_times"] == [.02, .04, .06]
    with pytest.raises(ValueError, match="disjoint"):
        split_manifest([train], [same_shape])
    with pytest.raises(ValueError, match="new mesh"):
        split_manifest([train], [validation], [train])
