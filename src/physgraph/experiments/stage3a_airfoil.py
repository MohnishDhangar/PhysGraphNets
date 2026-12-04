"""Restartable reference worker and native boundary audit for the Stage 2 meshes."""
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from physgraph.core.types import Mesh2D
from physgraph.evaluation.airfoil_flow import airfoil_loads
from physgraph.experiments.flow_cold_frames import NativeFrameSpool
from physgraph.experiments.flow_reference import mesh_fingerprint
from physgraph.experiments.stage1_dfg import write_json
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.stokes_boundary import stokes_facets
from physgraph.io.flow_archive import _save
from physgraph.physics.airfoil import RampedAirfoilFlow
from physgraph.profiling.flow_linear import file_sha256


def load_mesh(directory, angle):
    expected = next(row['mesh_sha256'] for row in json.loads(
        (directory/'geometry.json').read_text())['meshes'] if row['angle'] == angle and row['accepted'])
    with np.load(directory/f'mesh_{angle:02d}.npz', allow_pickle=False) as data:
        edges = data['boundary_edges']
        boundary = np.zeros(len(data['nodes']), dtype=bool)
        boundary[edges] = True
        mesh = Mesh2D(data['nodes'], data['triangles'], boundary, edges, data['boundary_edge_tags'])
    if mesh_fingerprint(mesh) != expected:
        raise ValueError('airfoil layout differs from Stage 2 admission')
    tags = mesh.boundary_edge_tags.copy()
    tags[tags == 'downstream'] = 'right'
    if set(tags) != {'right', 'upstream', 'airfoil_upper', 'airfoil_lower'}:
        raise ValueError('unexpected airfoil boundary partition')
    return replace(mesh, boundary_edge_tags=tags)


class TraceFlux:
    """Integrate the native quadratic trace on each oriented boundary edge."""
    def __init__(self, space, case):
        self.space, self.case = space, case
        self.edges = defaultdict(list)
        self.normals = defaultdict(list)
        for f in stokes_facets(space.mesh):
            self.edges[f.tag].append([*f.vertices, space.cells[f.cell,3+f.local_edge]])
            self.normals[f.tag].append(f.length*f.normal)
        self.edges = {tag: np.array(indices) for tag,indices in self.edges.items()}
        self.normals = {tag: np.array(values) for tag,values in self.normals.items()}
        self.prescribed = {tag: np.unique(self.edges[tag]) for tag in case.boundary_velocity}

    def evaluate(self, velocity, time):
        flux = {tag: float(np.einsum('ijk,j,ik->', velocity[ids], [1/6,1/6,2/3], self.normals[tag]))
                for tag,ids in self.edges.items()}
        trace = max(float(np.max(np.abs(velocity[ids]-self.case.boundary_velocity[tag](
                    self.space.points[ids],time)))) for tag,ids in self.prescribed.items())
        return dict(time_s=time, signed_net_flux=sum(flux.values()), boundary_flux=flux, trace=trace)


def archived_witness(stage2, output):
    records = {}
    for angle in (0,8):
        mesh = load_mesh(stage2/'results/runs/graded-naca', angle)
        space = taylor_hood_space(mesh)
        boundary = TraceFlux(space, RampedAirfoilFlow(.001,1.,4.))
        archived = stage2/f'results/runs/geometry/case_{angle}/request/Nstar.npz'
        with np.load(archived, allow_pickle=False) as data:
            metrics = boundary.evaluate(data['velocity'], float(data['time']))
        if abs(metrics['signed_net_flux']) > 1e-11 or metrics['trace'] > 1e-12:
            raise ValueError('archive violates the startup trace or conservation check')
        records[str(angle)] = dict(dofs=2*len(space.points)+len(mesh.nodes),
            triangles=len(mesh.triangles), archived_sha256=file_sha256(archived), **metrics)
    write_json(output, records)


def advance(mesh_directory, angle, output, *, last, history=None, history_sha256=None,
            arm='Nstar', dt=.02, horizon=40, checkpoint_every=4, on_checkpoint=None,
            diagnostic=None, mesh_override=None):
    from physgraph.fem.nonlinear_wake import PreparedWakeStep
    import subprocess
    import sys
    import time

    from decimal import Decimal

    if (dt not in (.02, .01, .005) or not np.isfinite(horizon) or horizon <= 0
            or Decimal(str(horizon)) % Decimal(str(dt)) != 0
            or not 1 <= last <= round(horizon/dt) or checkpoint_every < 1):
        raise ValueError('invalid airfoil timestep, horizon or checkpoint cadence')
    output.mkdir(parents=True)
    begun = time.perf_counter()
    mesh = load_mesh(mesh_directory, angle) if mesh_override is None else mesh_override
    identity = dict(mesh_sha256=mesh_fingerprint(mesh), dt=dt, arm=arm, angle=angle)
    case = RampedAirfoilFlow(.001,1.,4.)
    solver = PreparedWakeStep(mesh, case, dt, arm)
    if history is not None:
        if not history_sha256 or file_sha256(history) != history_sha256:
            raise ValueError('airfoil checkpoint digest differs')
        with np.load(history,allow_pickle=False) as saved:
            if any(saved[key].item() != value for key,value in identity.items()):
                raise ValueError('airfoil checkpoint configuration differs')
            start = int(saved['step'])
            if not 0 < start < last:
                raise ValueError('non-chronological restart')
            solver.load_timed_history(start*dt,saved['velocity'],(start-1)*dt,
                                      saved['older'],saved['pressure'],pressure_datum='natural')
    else:
        start = 0
    boundary = TraceFlux(solver.space, case)
    q = np.deg2rad(-angle)
    center = -.25*np.array([np.cos(q),np.sin(q)])
    spool = NativeFrameSpool(output/'native', (len(solver.space.points),2), (len(mesh.nodes),))
    checkpoints = {}
    write_json(output/'run.json', dict(identity=identity, start=start, last=last,
        pressure_datum='natural Laplacian conormal', precision='float64',
        restart_parent_sha256=history_sha256, source_sha256=file_sha256(__file__),
        cells=len(mesh.triangles), scalar_dofs=2*len(solver.space.points)+len(mesh.nodes),
        python=sys.version.split()[0], revision=subprocess.check_output(
            ['git','-C',str(Path(__file__).resolve().parents[3]),'rev-parse','HEAD'],text=True).strip()))
    for step in range(start+1,last+1):
        tick = time.perf_counter()
        record = solver.step(refresh_preconditioner=(step-1)%round(.08/dt)==0)
        u,p = solver.fields()
        metrics = boundary.evaluate(u,step*dt)
        if not all(np.isfinite(field).all() for field in (u,p)):
            raise ValueError('nonfinite field')
        if abs(metrics['signed_net_flux']) > 1e-11 or metrics['trace'] > 1e-12:
            raise ValueError('airfoil trace or conservation diagnostic failed')
        load = airfoil_loads(solver.space,u,p,chord=1.,density=1.,viscosity=.001,
                             freestream=1.,quarter_chord=center)
        if diagnostic is not None:
            load.update(diagnostic(solver.space,u,p))
        spool.append(u,p)
        if step%checkpoint_every==0 or step==last:
            older = solver.layout.older.x.array.reshape(-1,2)[solver.layout.velocity_to_canonical]
            checkpoint = output/f'step_{step:04d}.npz'
            _save(checkpoint, velocity=u, older=older, pressure=p, step=step, **identity)
            checkpoints[checkpoint.name] = file_sha256(checkpoint)
            if on_checkpoint is not None:
                on_checkpoint(checkpoint, step)
        with (output/'steps.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(step=step, advance_s=time.perf_counter()-tick,
                solve=record, diagnostics=metrics, load=load,
                checkpoint_sha256=checkpoints.get(f'step_{step:04d}.npz')),allow_nan=False)+'\n')
    write_json(output/'complete.json', dict(steps=last-start, elapsed_s=time.perf_counter()-begun,
        checkpoints=checkpoints, native={p.name: file_sha256(p) for p in spool.paths.values()}))
