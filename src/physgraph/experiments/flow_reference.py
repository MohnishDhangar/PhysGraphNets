"""Native DFG archive preparation shared by numerical and learned screens."""
from hashlib import sha256
import json

import numpy as np

from physgraph.core.types import Mesh2D
from physgraph.fem.split_flow import SplitFlow
from physgraph.fem.stokes import taylor_hood_space
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import array_frames, file_sha256


def _case(settings):
    return CylinderFlowCase(**(settings | {'center': tuple(settings['center'])}))


def _solver(mesh, case, dt):
    return SplitFlow(mesh, dt=dt, viscosity=case.viscosity, boundary_velocity=case.boundary_velocity,
                     oseen=True, direct=True, lagged_factor=True, scalar_momentum=True)


def _read_layout(path, dt):
    with np.load(path, allow_pickle=False) as archive:
        data = json.loads(str(archive['metadata']))
        times = archive['times']
        edges = archive['boundary_edges']
        nodes = archive['nodes']
        mesh = Mesh2D(nodes, archive['triangles'], np.isin(np.arange(len(nodes)), edges),
                      edges, archive['boundary_edge_tags'])
        if (not np.array_equal(times, dt*np.arange(len(times))) or
                not np.array_equal(archive['pressure_times'], times[1:]) or
                not _case(data['case']).matches_published_case):
            raise ValueError('reference case, field availability, or time grid changed')
    return mesh, times


def _read_seeds(path, config, coarse, *, layout=None):
    dt, sample = config['reference_dt'], config['sample_dt']
    stride = round(sample/dt)
    windows = [(round(first/dt), round(last/dt)) for first, last in config['horizons']]
    mesh, times = _read_layout(path,dt) if layout is None else layout
    targets = [step for a,b in windows for step in range(a+stride,b+1,stride)]
    previous = stride if coarse else 1
    velocity_ids = targets+[index for a,_ in windows for index in (a, max(0,a-previous))]
    u = array_frames(path, 'velocity', velocity_ids)
    p = array_frames(path, 'pressure', [i-1 for i in targets+[a for a,_ in windows if a]])
    return mesh, [dict(start=a, previous=u[a], older=u[max(0,a-previous)],
                       prior=p[a-1] if a else np.zeros(len(mesh.nodes)),
                       times=times[a+stride:b+1:stride],
                       truth={name: np.asarray([fields[i-offset] for i in range(a+stride,b+1,stride)])
                              for name, fields, offset in (('velocity',u,0),('pressure',p,1))})
                  for a,b in windows]


def _initial_pressure(layout, seed):
    pressure = seed['prior'].copy()
    pressure[layout.pressure_to_native[layout.outlet_dofs]] = 0.
    return pressure


def _verified(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"archive or config digest mismatch: {path}")
    return path


def _reference(path, digest, protocol, coarse, *, include_seeds=True):
    _verified(path, digest)
    layout = _read_layout(path,protocol["reference_dt"])
    mesh, _ = layout
    space = taylor_hood_space(mesh)
    level = protocol["coarse_level" if coarse else "fine_level"]
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        if (metadata["level"] != level or metadata["dt"] != protocol["reference_dt"]
                or metadata["scheme"] != "BDF2 with BE startup"
                or metadata["outlet"] != "zero Laplacian conormal"
                or not np.array_equal(data["velocity_nodes"], space.points)
                or not np.array_equal(data["velocity_cells"], space.cells)):
            raise ValueError("reference scheme or native DOF ordering mismatch")
    if include_seeds:
        return _read_seeds(path,protocol,coarse,layout=layout)
    return mesh, None


def mesh_fingerprint(mesh):
    digest = sha256()
    for array in (mesh.nodes, mesh.triangles, mesh.boundary_edges, mesh.boundary_edge_tags):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()
