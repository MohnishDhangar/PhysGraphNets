"""Bounded Phase C0 evidence assembly. No calls to trajectory evolution."""

import csv
import json
import platform
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from physgraph.experiments.stage3b.geometry import refine
from physgraph.fem.stokes import taylor_hood_space
from physgraph.foundation.records import resources, runtime

from .dataset import RESERVE
from .fixtures import geometries, layouts, probes
from .geometry import check
from .graph import reach
from .independence import compare
from .meshing import generate, motion_control, plan, read
from .quality import audit
from .records import sha
from .validation import Admission, admit
from .verification import permute, stokes_control, verify

REFINE = ("circle", "ellipse", "rectangle_rot", "concave", "harmonic", "naca0012")


def _publish(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _prepare(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    check(
        shutil.disk_usage(root).free >= RESERVE + 128_000_000,
        "preserve 25 GB disk reserve",
    )
    return root


def _summary(path, runs, graphs):
    """Per-case stages, with a few scalars for spreadsheet inspection."""
    rows = []
    for key, run in runs.items():
        q = run.get("quality", {})
        g = graphs.get(key, {})
        checks = [
            *run.get("errors", {}).values(),
            *run.get("permutation_errors", {}).values(),
        ]
        rows.append(
            dict(
                name=key,
                **run["status"],
                mesh_id=q.get("mesh_id"),
                vertices=q.get("vertices"),
                triangles=q.get("triangles"),
                mixed_scalars=q.get("mixed_scalars"),
                min_angle_deg=q.get("regions", {})
                .get("full", {})
                .get("min_angle", {})
                .get("min"),
                first_layer_m=q.get("first_layer_height", {}).get("median"),
                min_clearance_cells=q.get("min_clearance_cells"),
                generator_s=run.get("generator", {}).get("seconds"),
                max_control_error=max(checks, default=None),
                max_stokes_error=max(
                    run.get("stokes_errors", {}).values(), default=None
                ),
                far_wake_hops=g.get("probe_hops", [None])[-1],
            )
        )
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def environment():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    files = sorted(Path(__file__).parent.glob("*.py"))
    hardware = {}
    if platform.system() == "Linux":
        snapshot = resources()
        hardware = {
            k: snapshot[k]
            for k in (
                "cpu",
                "physical",
                "logical",
                "threading",
                "libraries",
                "memory_KiB",
            )
        }
    return dict(
        schema="c0-study/1",
        revision=revision,
        source={p.name: sha(p) for p in files},
        versions=runtime(),
        processor=platform.machine(),
        platform=platform.system(),
        hardware=hardware,
        reserve_bytes=RESERVE,
        free_bytes=shutil.disk_usage(".").free,
        training=False,
        transient_CFD="NOT_TESTED",
    )


def _verify(mesh, case, entry, stage, solve):
    stage["quality"] = "RUNNING"
    entry["quality"] = audit(mesh, case)
    stage["quality"] = entry["quality"]["status"]
    stage["mixed"] = "RUNNING"
    t = perf_counter()
    space = taylor_hood_space(mesh)
    entry["space_s"] = perf_counter() - t
    check(
        2 * len(space.points) + len(mesh.nodes) == entry["quality"]["mixed_scalars"],
        "mixed space mismatch",
    )
    stage["mixed"] = "PASS"
    stage["polynomial"] = "RUNNING"
    t = perf_counter()
    entry["errors"] = verify(space, case)
    stage["polynomial"] = "PASS"
    stage["manufactured"] = "RUNNING"
    entry["permutation_errors"] = verify(permute(mesh), case)
    if solve:
        stage["stokes"] = "RUNNING"
        entry["stokes_errors"] = stokes_control(mesh)
        stage["stokes"] = "PASS"
    entry["verification_s"] = perf_counter() - t
    stage["manufactured"] = "PASS"


def mesh_experiment(root, tool):
    from .figures import atlas, graph_views, mesh_views

    root = _prepare(root)
    out = root / "evidence"
    out.mkdir()
    result = environment()
    result["admission_sensitivity"] = {
        name: {
            str(n): admit(g, Admission(ulps=n))["tolerance_m"] for n in (32, 128, 512)
        }
        for name, g in geometries().items()
    }
    graphs = {}
    meshes = {}
    cases = {}
    pairs = {}
    runs = {}
    _publish(
        out / "examples.json", {name: g.resolve() for name, g in geometries().items()}
    )
    for name, g in geometries().items():
        recipes = list(layouts(g, name))
        if name in ("ellipse", "concave"):
            recipes.append(("I", g, recipes[0][-1]))
            recipes.append(("W", g, recipes[0][-1]))
        if name in REFINE:
            recipes.append(("R", g, recipes[0][-1]))
        for code, geo, r in recipes:
            key = name + "-" + code
            print(key, flush=True)
            stage = {
                k: "NOT_TESTED"
                for k in (
                    "specification",
                    "validity",
                    "generation",
                    "import",
                    "repeat",
                    "quality",
                    "mixed",
                    "polynomial",
                    "manufactured",
                    "independence",
                    "graph",
                    "stokes",
                    "CFD",
                )
            }
            stage["training"] = "BLOCKED"
            runs[key] = entry = dict(status=stage)
            folder = root / key
            try:
                if code in ("I", "W", "R"):
                    check(name + "-A" in meshes, "missing validated parent")
                stage["specification"] = "RUNNING"
                geo.resolve()
                stage["specification"] = "PASS"
                stage["validity"] = "RUNNING"
                case = plan(geo, r)
                stage["validity"] = "PASS"
                entry["request"] = case.record()
                stage["generation"] = "RUNNING"
                if code in ("R", "I", "W"):
                    start = perf_counter()
                    base = meshes[name + "-A"]
                    region = "interior" if code == "I" else "body"
                    mesh = refine(base) if code == "R" else motion_control(base, region)
                    entry["generator"] = dict(
                        method="affine-red"
                        if code == "R"
                        else region + "-laplacian-0.32",
                        parent=name + "-A",
                        seconds=perf_counter() - start,
                    )
                    stage["generation"] = "PASS"
                    stage["import"] = "IN_MEMORY"
                else:
                    entry["generator"] = generate(case, folder, tool)
                    stage["generation"] = "PASS"
                    stage["import"] = "RUNNING"
                    start = perf_counter()
                    mesh, _ = read(case, folder / "mesh.msh")
                    entry["import_s"] = perf_counter() - start
                    stage["import"] = "PASS"
                    stage["repeat"] = "RUNNING"
                    replica = generate(case, root / ("repeat-" + key), tool)
                    entry["repeat"] = replica
                    stage["repeat"] = (
                        "PASS"
                        if all(
                            replica[k] == entry["generator"][k]
                            for k in ("version", "geo_sha256", "mesh_sha256")
                        )
                        else "DIFFERENT"
                    )
                _verify(
                    mesh,
                    case,
                    entry,
                    stage,
                    code == "A"
                    and name in ("ellipse", "concave", "square", "naca0012"),
                )
                stage["graph"] = "RUNNING"
                graphs[key] = reach(mesh, probes(geo))
                stage["graph"] = "PASS"
                meshes[key], cases[key] = mesh, case
            except (ValueError, RuntimeError, OSError) as error:
                for k in stage:
                    if stage[k] == "RUNNING":
                        stage[k] = "FAIL"
                entry["failure"] = str(error)
                print("FAILED", key, error, flush=True)
        for code, _, _ in recipes[1:]:
            left = name + ("-D0" if code == "D" else "-A")
            right = name + "-" + code
            if left in meshes and right in meshes:
                pair = compare(meshes[left], cases[left], meshes[right], cases[right])
                pairs[right] = pair
                for key in [left, right]:
                    runs[key]["status"]["independence"] = "MEASURED"
    result["runs"] = runs
    _publish(out / "meshes.json", result)
    _publish(out / "comparisons.json", pairs)
    _publish(out / "graphs.json", graphs)
    _summary(out / "cases.csv", runs, graphs)
    check(len(meshes) == len(runs), "inspect failed stages in meshes.json")
    atlas(meshes, cases, out)
    mesh_views(meshes, cases, out)
    graph_views(graphs, out)


def historical_experiment(root, work):
    from physgraph.foundation.trajectory import state
    from physgraph.teacher.case import Channel

    from .cpu import observed_steps
    from .geometry import from_channel
    from .historical import SPEC, archive_mesh, blocks, sample, split_witness
    from .history import preserve, verify_history
    from .storage import benchmark, projection

    root = _prepare(root)
    info = environment()
    graphs = {}
    meshes = {}
    case = plan(from_channel(Channel(SPEC)))
    for job in ("F32", "R32", "F32-H1", "R32-H1"):
        meshes[job] = mesh = archive_mesh(work, job)
        graphs[job] = reach(mesh, [[0.35, 0.2], [0.50, 0.2], [0.70, 0.2]])
    info["graphs"] = graphs
    info["observed_steps"] = {
        name: observed_steps(work, name) for name in ("F32-H1", "R32-H1")
    }
    info["historical_comparisons"] = {
        a + "_vs_" + b: compare(meshes[a], case, meshes[b], case)
        for a, b in [
            ("F32", "R32"),
            ("F32-H1", "R32-H1"),
            ("F32", "F32-H1"),
            ("R32", "R32-H1"),
        ]
    }
    info["projection"] = projection()
    info["case"] = "F32-H1 last 12 native frames"
    with TemporaryDirectory(dir=root) as tmp:
        series = sample(work, tmp)
        info["storage"] = benchmark(series.fields, tmp)
        info["reference_id"] = series.reference_id
        _publish(root / "sample_metadata.json", series.meta)
        info["round_trip_max_abs"] = 0.0
        info["native_source"] = series.meta["run"]["provenance"]
        _, paths = blocks(work, "F32-H1")
        h = json.loads((paths[-1] / "segment.json").read_bytes())
        receipt = dict(
            reference_id=series.reference_id, trajectory_id=series.meta["trajectory_id"]
        )
        controller = {k: h[k] for k in ("next", "refresh_next")}
        prior = state(paths[-1], h["cursor"])["older"]
        tip = sha(paths[-1] / "segment.json")
        pin = preserve(tmp, receipt, -1, h["cursor"] - 1, prior, controller, tip)
        info["archival_control"] = verify_history(
            tmp, receipt, -1, pin, controller, tip
        )
    _publish(root / "storage.json", info)
    _publish(root / "historical_splits.json", split_witness())


def cpu_experiment(root):
    from .cpu import profile

    root = _prepare(root)
    _publish(root / "cpu.json", environment() | profile(root, repeats=5))
