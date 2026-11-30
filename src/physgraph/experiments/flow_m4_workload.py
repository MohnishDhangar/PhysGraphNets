"""Frozen M4 grids, independent reference intake and bounded worker requests."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from physgraph.evaluation.flow_wake_lift import CylinderLift
from physgraph.evaluation.stokes import stokes_boundary_integrals
from physgraph.fem.stokes import StokesResult
from physgraph.experiments.flow_cold_frames import NativeFrameSpool, reference_frames
from physgraph.experiments.flow_m3_cold import spool_for
from physgraph.experiments.flow_m3_reference import ROOT, frozen_settings, schedule
from physgraph.experiments.flow_n1_m3 import _json
from physgraph.experiments.flow_nonlinear_wake import _request
from physgraph.experiments.flow_reference import mesh_fingerprint
from physgraph.fem.stokes import taylor_hood_space
from physgraph.io.flow_archive import FlowArchive
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.cylinder_flow_remesh import cylinder_flow_remesh
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256

PROTOCOL = ROOT / "configs/experiments/flow_m4_v1.json"


def load_protocol():
    digest = file_sha256(PROTOCOL)
    cfg = _json(PROTOCOL)
    if (PROTOCOL.with_suffix(".sha256").read_text().split() != [digest, PROTOCOL.name]
            or cfg["schema"] != 1 or cfg["memory_reserve_bytes"] != 512*1024**2):
        raise ValueError("unverified M4 protocol or reserve")
    return cfg, digest


def geometry(spec, config):
    case = CylinderFlowCase()
    level, name = spec["level"], spec["mesh"]
    mesh = (cylinder_flow_mesh(case, level) if name == "original"
            else cylinder_flow_remesh(case, level, **config["remeshes"][name]))
    original, _ = frozen_settings()
    dt, final = spec["dt"], spec["steps"]
    return SimpleNamespace(case=case, mesh=mesh, space=taylor_hood_space(mesh), dt=dt, final=final,
                           wake_ids=list(range(round(original["dense_from"]/dt), final+1)))


def output_schedule(grid, spec, screen):
    if spec["cadence"] == "every_solved_step":
        return list(range(1, grid.final+1)), []
    return schedule(grid, screen)


def geometry_record(grid):
    quality = mesh_quality(grid.mesh)
    triangles = grid.mesh.nodes[grid.mesh.triangles]
    a, b = triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]
    minimum = float(np.min((a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/2))
    if minimum <= 0 or quality["holes"] != 1:
        raise ValueError("DFG mesh has nonpositive orientation or wrong topology")
    return dict(mesh_sha256=mesh_fingerprint(grid.mesh), velocity_dofs=2*len(grid.space.points),
                pressure_dofs=len(grid.mesh.nodes), minimum_signed_area=minimum, mesh_quality=quality)


def checked_reference(path, grid, *, prefix=False):
    """Accept only native BDF2 with complete independently checked coverage."""
    archive = FlowArchive(path)
    c = archive.index["contract"]
    m = _json(path.parent / "manifest.json")
    checks = m["metrics"]["checks"]
    independent = m["metrics"].get("fenicsx", {})
    if (archive.completed_steps < (1 if prefix else grid.final)
            or c["dt"] != grid.dt or c["initial_time"] != 0.
            or c["scheme"] != "bdf2" or c["mean_gauge"] or c["viscosity"] != grid.case.viscosity
            or c["problem_id"] != "dfg_2d3/v1" or c["quadrature_order"] != 4
            or c["precision"] != "float64" or c["viscous_form"] != "laplacian"
            or c["traction_tags"] != ["right"]
            or set(c["dirichlet_tags"]) != set(grid.case.dirichlet_tags)
            or mesh_fingerprint(archive.space.mesh) != mesh_fingerprint(grid.mesh)
            or not np.array_equal(archive.space.points, grid.space.points)
            or not np.array_equal(archive.space.cells, grid.space.cells)
            or m["git_dirty"] is not False or not m["code_revision"] or not m["source_sha256"]
            or not checks or not all(checks.values())
            or not independent.get("passed") or not independent.get("initial_projection_compared")
            or independent.get("steps_compared") != archive.completed_steps):
        raise ValueError("complete independently verified native BDF2 reference is missing or incompatible")
    lift = CylinderLift(grid.space, grid.case)
    phases = {round(t/grid.dt) for t in (.02, 3., 4., 5.5) if t <= grid.dt*min(grid.final,archive.completed_steps)}
    force = []
    first = 0
    for segment in archive.iter_segments():
        if not first and np.any(segment.velocity[0]):
            raise ValueError("independent reference does not start at physical rest")
        for i in sorted(phases.intersection(range(first+1, first+len(segment.times)))):
            at = i-first
            u, p = segment.velocity[at], segment.pressure[at-1]
            older = segment.velocity[at-2] if at > 1 else segment.velocity_before_segment
            data = StokesResult(grid.space, u, p, dict(body_force=[0., 0.]), grid.case.viscosity, "laplacian")
            surface = -np.asarray(stokes_boundary_integrals(data)["by_tag"]["cylinder"]["force_on_fluid"])
            row, _ = lift.row(i*grid.dt, u, p)
            volume, _ = lift.weak_reaction(u,p,segment.velocity[at-1],older,grid.dt)
            surface_error = float(np.max(np.abs(surface/grid.case.force_scale-[row["drag"],row["lift"]])))
            reaction_error = float(np.max(np.abs(volume-segment.velocity_reactions[at-1])))
            if max(surface_error,reaction_error) > 1e-10 or row["boundary_error"] > 1e-12:
                raise ValueError("native forces, outlet reactions or reference trace failed")
            force.append(dict(time_s=i*grid.dt, surface_error=surface_error, reaction_error=reaction_error))
        first += len(segment.pressure)
    files = {p.name:file_sha256(p) for p in sorted(path.iterdir()) if p.suffix in (".npz", ".json")}
    return dict(path=str(path), format="segments", files=files, force=force,
                manifest_sha256=file_sha256(path.parent/"manifest.json"), completed_steps=first,
                source=m["code_revision"], source_sha256=m["source_sha256"])


def verify_registered_reference(reference):
    from physgraph.experiments.flow_m3_cold_study import verify

    path = Path(reference["path"])
    if reference["format"] == "npz":
        verify(path, reference["archive_sha256"])
    else:
        verify(path.parent/"manifest.json", reference["manifest_sha256"])
        for name, checksum in reference["files"].items():
            verify(path/name, checksum)
    return path


def native_frames(path, ids):
    if path.is_file():
        yield from reference_frames(path, ids)
        return
    pending = iter(ids)
    i = next(pending, None)
    if i is None:
        return
    base = 0
    for segment in FlowArchive(path).iter_segments():
        end = base+len(segment.pressure)
        while i is not None and base < i <= end:
            yield i, segment.velocity[i-base], segment.pressure[i-base-1]
            i = next(pending, None)
        if i is None:
            return
        base = end
    raise ValueError("reference missing a requested native frame")


def profile_seed(reference, start, grid, destination):
    from physgraph.io.flow_archive import _save

    path = verify_registered_reference(reference)
    data = list(native_frames(path, [start-1,start]))
    if len(data) != 2:
        raise ValueError("profile has no compatible consecutive native history")
    _save(destination, velocity=data[1][1], older=data[0][1], pressure=data[1][2],
          step=start, dt=grid.dt, mesh_sha256=mesh_fingerprint(grid.mesh))
    return file_sha256(destination)


def integrate(job, folder, timing, setup_start):
    from physgraph.experiments.flow_m3_cold_study import verify

    cfg, digest = load_protocol()
    spec = cfg["campaigns"][job["campaign"]]
    if digest != job["protocol_sha256"]:
        raise ValueError("worker protocol was changed")
    cold = job["kind"] == "cold"
    expected = (job["start"] == 0 and job["last"] == spec["steps"] and "seed_sha256" not in job
                if cold else job["kind"] == "profile" and job["last"]-job["start"] == cfg["profile_steps"]
                and job["start"] in [round(t/spec["dt"]) for t in cfg["profile_times_s"]])
    if not expected or not 0 <= job["start"] < job["last"] <= spec["steps"]:
        raise ValueError("invalid evolution interval or seeded cold request")
    if set(job) - {"kind","campaign","protocol_sha256","start","last","arm","mesh_sha256",
                   "seed_sha256","cap_s","runtime","revision","source_sha256","started_utc",
                   "memory_cap_bytes","disk_cap_bytes","supervisor_pid"}:
        raise ValueError("unexpected worker input, including reference paths")
    grid = geometry(spec,cfg)
    if mesh_fingerprint(grid.mesh) != job["mesh_sha256"]:
        raise ValueError("worker geometry mismatch")
    _, screen = frozen_settings()
    emitted, locked = output_schedule(grid,spec,screen)
    start = job["start"]
    if not cold:
        emitted, locked = list(range(start+1,job["last"]+1)), []
    if start:
        with np.load(verify(folder/"seed.npz", job["seed_sha256"]), allow_pickle=False) as seed:
            if (seed["step"] != start or seed["dt"] != grid.dt
                    or seed["mesh_sha256"] != job["mesh_sha256"]):
                raise ValueError("profile restart history identity mismatch")
            grid.u = {start:seed["velocity"],start-1:seed["older"]}
            grid.p = {start:seed["pressure"]}
    raw = None
    if spec["cadence"] == "every_solved_step":
        raw = NativeFrameSpool(folder/"native_fields",(len(grid.space.points),2),(len(grid.mesh.nodes),))
    return _request(grid,job["arm"],start,job["last"],emitted,locked,screen,folder/"fields.npz",
                    max_seconds=job["cap_s"],timing_event=timing,frame_spool=spool_for(grid,folder),
                    setup_start=setup_start,seeded_profile=bool(start),step_archive=raw)
