"""Archive and frozen scoring checks for the N1 timing experiment."""
import json
from pathlib import Path
import zipfile

import numpy as np

from physgraph.evaluation.flow_model_screen import ScreenChecks, score_screen
from physgraph.experiments.flow_reference import _verified, mesh_fingerprint
from physgraph.experiments.flow_pressure_lift import Reference
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.quality import mesh_quality

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/experiments"
FROZEN = "458609b9ca60f3e039b424fe6d39ee510b59bf727fee18a59b1b445eb01d35d0"
SCREEN = "ef849b7273843c287fd5f84a06f26b6017e42bead2707e000952bee271b43725"
LEVEL8 = "88a3d027a3c23484fccdb70e6e2b165c6a5f3f648e904a6479b666566bd0d071"
HISTORICAL = "9a2db57e2836df09b8f0c3b94ca0f2cb82ab0bcccdc19c5a564b84a6cbfb69d8"


def frozen_settings():
    return (json.loads(_verified(CONFIG / "flow_nonlinear_wake_v1.json", FROZEN).read_text()),
            json.loads(_verified(CONFIG / "flow_model_screen.json", SCREEN).read_text()))


def reference_for(config, path, *, profile_interval=None):
    original, screen = frozen_settings()
    level = config["level"]
    if level == 8 and config["archive_sha256"] != LEVEL8:
        raise ValueError("a different level-8 archive is incompatible")
    reference = Reference(path, original | {"reference_sha256": config["archive_sha256"]},
                          screen | {"fine_level": level},profile_interval=profile_interval)
    if reference.final != 1232 or reference.dt != .005:
        raise ValueError("expected 1232 steps on the frozen grid")
    return reference, screen, original


def verify_reference(config, archive):
    reference, screen, _ = reference_for(config, archive)
    level = config["level"]
    case, mesh = reference.case, reference.mesh
    mesh_hash = mesh_fingerprint(mesh)
    expected = cylinder_flow_mesh(case, level)
    if mesh_hash != mesh_fingerprint(expected):
        raise ValueError("reference mesh differs from the declared DFG mesh")
    vertices = mesh.nodes[mesh.triangles]
    a, b = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
    area = (a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])/2
    if np.min(area) <= 0 or np.any(reference.u[0]):
        raise ValueError("nonpositive cell orientation or nonzero starting history")
    with np.load(archive, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        times = data["times"]
        if (metadata["viscous_form"] != "laplacian" or metadata["quadrature_order"] != 4
                or metadata["dirichlet_tags"] != ["bottom", "cylinder", "left", "top"]
                or not metadata["initial_pressure"].startswith("absent;")
                or len(times) <= reference.final):
            raise ValueError("incompatible archived pressure/velocity formulation")
    with zipfile.ZipFile(archive) as zipped:
        shapes = {}
        for field in ("velocity", "pressure", "velocity_reactions"):
            with zipped.open(field + ".npy") as stream:
                version = np.lib.format.read_magic(stream)
                header = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}[version]
                shape, fortran, dtype = header(stream)
                if fortran or dtype != np.dtype("float64"):
                    raise ValueError("archived fields require C-order float64")
                shapes[field] = shape
    nv, np_ = len(reference.space.points), len(mesh.nodes)
    if shapes != dict(velocity=(len(times), nv, 2), pressure=(len(times)-1, np_),
                      velocity_reactions=(len(times)-1, nv, 2)):
        raise ValueError("native field lengths or DOFs are incompatible")
    force = reference.force_verification(archive)
    for row in force:
        if (np.max(np.abs(np.subtract(row["surface_coefficients"], row["native_coefficients"]))) > 1e-10
                or row["volume_reaction_max_nodal_error"] > 1e-10):
            raise ValueError("archive force or archived natural-outlet reaction mismatch")
    archive_trace = max(row["boundary_error"] for row in reference.rows.values())
    if archive_trace > screen["max_boundary_error"]:
        raise ValueError("archived trace differs from the prescribed trace")
    provenance = dict(source_sha256=metadata["launch_source_sha256"])
    if level == 16:
        manifest = json.loads(_verified(archive.with_name("manifest.json"),
                                       config["archive_manifest_sha256"]).read_text())
        audit = json.loads(_verified(archive.parent.parent / "artifact_audit.json",
                                     config["artifact_audit_sha256"]).read_text())
        independent = manifest["metrics"]["fenicsx"]
        records = [row for row in audit["metrics"]["archives"]
                   if row["sha256"] == config["archive_sha256"]]
        if (manifest["code_revision"] != config["archive_revision"]
                or manifest["source_sha256"] != metadata["launch_source_sha256"]
                or not manifest["metrics"]["checks"]["source_unchanged"]
                or not all(manifest["metrics"]["checks"].values())
                or not independent["passed"] or not independent["initial_projection_compared"]
                or independent["steps_compared"] != len(times)-1
                or not audit["metrics"]["checks"]["independent"] or len(records) != 1
                or not records[0]["time_pressure_alignment"] or not records[0]["finite_fields"]
                or records[0]["triangles"] != len(area) or records[0]["nodes"] != np_):
            raise ValueError("missing independent level-16 verification or provenance disagreement")
        provenance.update(code_revision=manifest["code_revision"], historical_git_dirty=manifest["git_dirty"],
                          independent={k:v for k,v in independent.items() if k != "snes_iterations"},
                          historical_study_status=audit["metrics"]["scientific_status"],
                          historical_refinement_checks=audit["metrics"]["checks"])
    return dict(archive_sha256=config["archive_sha256"], mesh_sha256=mesh_hash,
                velocity_dofs=2*nv, pressure_dofs=np_, mesh_quality=mesh_quality(mesh),
                minimum_signed_area=float(area.min()), pressure_start_s=float(times[1]),
                archive_final_time_s=float(times[-1]), force=force, largest_archived_trace=archive_trace,
                provenance=provenance)


def schedule(reference, screen):
    stride = round(screen["sample_dt"]/reference.dt)
    locked = [i for a,b in screen["horizons"]
              for i in range(round(a/reference.dt)+stride, round(b/reference.dt)+1, stride)]
    return sorted(set(locked).union(reference.wake_ids)), locked


def rescore(reference, screen, path, reported=None):
    """Re-evaluate the serialized native P2/P1 fields with the original screen."""
    emitted, locked = schedule(reference, screen)
    evaluator = ScreenChecks(reference.space, reference.case)
    with np.load(path, allow_pickle=False) as storage:
        if (not np.array_equal(storage["times"], np.asarray(emitted)*reference.dt)
                or not np.array_equal(storage["field_times"], np.asarray(locked)*reference.dt)
                or storage["cylinder_pressure"].shape != (len(emitted), *reference.lift.theta.shape)
                or not np.isfinite(storage["cylinder_pressure"]).all()):
            raise ValueError("serialized output contract or time grid mismatch")
        fields = {k:storage[k] for k in ("velocity", "pressure")}
        if (fields["velocity"].shape != (len(locked),len(reference.space.points),2)
                or fields["pressure"].shape != (len(locked),len(reference.mesh.nodes))
                or not all(v.dtype == np.float64 and np.isfinite(v).all() for v in fields.values())):
            raise ValueError("invalid native emitted fields")
    results = []
    for window, indices in enumerate(np.split(np.arange(len(locked)), 2)):
        ids = [locked[i] for i in indices]
        times = [i*reference.dt for i in ids]
        prediction = {k:v[indices] for k,v in fields.items()}
        truth = dict(velocity=np.stack([reference.u[i] for i in ids]),
                     pressure=np.stack([reference.p[i] for i in ids]))
        actual, expected = ([evaluator.check(u,p,t) for u,p,t in
                             zip(f["velocity"],f["pressure"],times,strict=True)] for f in (prediction,truth))
        row = score_screen(reference.space,reference.case,prediction,truth,actual,expected,screen)
        if reported is not None:
            previous = reported[window]
            if row["checks"] != previous["checks"] or any(
                abs(x-previous[k][name]) > 1e-12 for k in ("fields","observables","maxima")
                for name,x in row[k].items()
            ):
                raise ValueError("locked scorer disagreement")
        results.append(dict(times_s=times, **row))
    return results
