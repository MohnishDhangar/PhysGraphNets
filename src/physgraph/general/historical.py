"""Read-only adapters for the reviewed A/B records. No evolution entry points."""

import json
from pathlib import Path

import numpy as np

from physgraph.core.types import Mesh2D
from physgraph.foundation.trajectory import state
from physgraph.teacher.case import Channel

from .dataset import RESERVE, Run, export, open_reference, static
from .geometry import check, digest, from_channel
from .records import sha
from .splits import Identity, audit, manifest

BASE = Path("docs/numerical-foundation-phase-a-b")
SPEC = Path("configs/teacher/ellipse-lift.json")


def _json(path):
    return json.loads(path.read_bytes())


def sources(job):
    table = _json(BASE / "mesh_manifest.json")
    check(job in table, "unknown historical job")
    return table[job], _json(BASE / "verified.json")[job]


def archive_mesh(work, job):
    info, _ = sources(job)
    path = Path(work) / job / "graph.npz"
    check(sha(path) == info["graph_sha256"], "graph differs from reviewed mesh")
    with np.load(path, allow_pickle=False) as data:
        x, t, b = data["vertices"], data["triangles"], data["boundary"]
        mask = np.zeros(len(x), bool)
        mask[b] = True
        tags = dict(zip(map(tuple, data["edges"]), data["tags"], strict=True))
        return Mesh2D(x, t, mask, b, np.array([tags[tuple(sorted(e))] for e in b]))


def split_witness():
    rows = []
    for job in ("F32", "R32", "F32-H1", "R32-H1"):
        info, v = sources(job)
        run = v["run_id"] if "run_id" in v else v["contract"]["trajectory"]
        g = from_channel(Channel(SPEC))
        rows.append(
            Identity.from_geometry(
                g,
                trajectory=run,
                mesh=info["mesh_sha256"],
                condition=info["keys"]["physical"],
                method="historical",
                resolution=2 if job.endswith("H1") else 1,
                chain=run,
            )
        )
    assignment = {
        r.trajectory: "train" if i % 2 == 0 else "test" for i, r in enumerate(rows)
    }
    report = audit(rows, assignment)
    check(not report["passed"], "historical layout leak missed")
    return dict(
        rejected_geometry_split=report,
        diagnostic_mesh_only=manifest(
            rows, "unseen_mesh", assignment=assignment, ratios=(0.5, 0.0, 0.5)
        ),
        geometry_grouped=manifest(rows, ratios=(1.0, 0.0, 0.0)),
    )


def blocks(work, job):
    """Validate all immutable file hashes and links against the published terminal tip."""
    info, v = sources(job)
    cfg = _json(BASE / (job + "-resolved.json"))
    check(
        digest(cfg) == v["run_id"] and cfg["mesh_sha256"] == info["mesh_sha256"],
        "unknown resolved identity",
    )
    parent = None
    paths = []
    for name in ("pilot", "full"):
        root = Path(work) / name / job
        check(_json(root / "resolved.json") == cfg, "changed native run identity")
        paths.extend(sorted(root.glob("segment-*")))
    check(len(paths) == v["frames"], "incomplete chain")
    for directory in paths:
        header = directory / "segment.json"
        data = _json(header)
        check(
            data["run_id"] == v["run_id"]
            and data["parent"] == parent
            and data["status"] == "CHECKPOINTED"
            and data["cursor"] == int(directory.name.split("-")[-1])
            and set(data["files"]) == {"field.npz", "older.npz", "observations.json"},
            "conflicting checkpoint",
        )
        for file, h in data["files"].items():
            check(sha(directory / file) == h, "damaged historical file " + file)
        parent = sha(header)
    check(parent == v["tip"], "unverified terminal tip")
    return cfg, paths


def sample(work, out, job="F32-H1", count=12, reserve=RESERVE):
    """Re-export a bounded, contiguous late window under a distinct product identity."""
    cfg, paths = blocks(work, job)
    check(1 <= count <= 32, "sample size outside benchmark budget")
    paths = paths[-count:]
    _, v = sources(job)
    native = archive_mesh(work, job)
    link = static(out, native, from_channel(Channel(SPEC)), reserve)
    p = cfg["physics"]
    s = cfg["scales"]
    case = cfg["contract"]["configuration"]
    first = _json(paths[0] / "segment.json")
    run = Run(
        physics=dict(
            equation="incompressible-laplacian",
            units=cfg["units"],
            pressure_datum=p["pressure_datum"],
            density=p["density"],
            viscosity=p["viscosity"],
            forcing=p["forcing"],
            initial=p["initial"],
            scales=dict(length=s["length"], velocity=s["velocity"]),
            loads=s,
            boundary=dict(
                wall=p["walls"],
                obstacle=p["walls"],
                outlet=p["outlet"],
                inlet={k: p[k] for k in ["inlet", "peak_speed", "period_half_s"]},
            ),
        ),
        solver=dict(
            method=case["integrator"],
            versions=cfg["environment"],
            source_id=digest(cfg["source"]),
            precision=cfg["precision"],
            options=dict(
                configuration=case, gmres=cfg["gmres"], nonlinear=cfg["nonlinear"]
            ),
        ),
        dt=case["dt"],
        output_dt=cfg["field_interval"],
        frames=len(paths),
        first_step=first["cursor"],
        provenance=dict(
            run_id=v["run_id"],
            revision=cfg["source_base"],
            source_id=v["tip"],
            origin="A/B sealed sample",
            legacy=cfg["contract"],
            kind="native-fp64",
            mesh_id=link["mesh_id"],
        ),
        eligibility=dict(training="BLOCKED", new_geometry="NOT_TESTED"),
        recovery=dict(
            mode="continuation", chain=v["run_id"], parent_checkpoint=first["parent"]
        ),
    )

    def frames():
        for directory in paths:
            observation = _json(directory / "observations.json")["sample"]
            entry = state(directory, observation["step"])
            yield (
                observation["step"],
                observation["time"],
                entry["velocity"],
                entry["pressure"],
                observation,
            )

    receipt = export(out, link, run, frames(), reserve)
    series = open_reference(out, **receipt)
    for i, (_, _, u, p, _) in enumerate(frames()):
        a, b = series.frame(i)
        check(
            a.tobytes() == u.tobytes() and b.tobytes() == p.tobytes(),
            "historical mixed round trip",
        )
    return series
