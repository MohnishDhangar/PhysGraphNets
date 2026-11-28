"""Measure cold-request headroom before fitting a coarse momentum closure."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.evaluation.flow_pignn import evaluate_flow
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.experiments.flow_model_screen import _run_arm
from physgraph.experiments.flow_pignn_dev import _reference, _verified
from physgraph.fem.flow_transfer import velocity_pressure_interpolators
from physgraph.fem.stokes import taylor_hood_space
from physgraph.io.flow_archive import _save
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256

MODES = ("fine_oseen_projected", "coarse_separate", "coarse_shared")
SEED_KEYS = ("start", "previous", "older", "prior")


def closure_headroom(attempts, repeats, minimum_speedup, minimum_reserve):
    rows = []
    for window in (0, 1):
        grouped = {}
        for mode in MODES:
            selected = [r for r in attempts if r["mode"] == mode and r["window"] == window]
            if (sorted(r["repeat"] for r in selected) != list(range(repeats))
                    or any(r["status"] != "completed" for r in selected)):
                break
            grouped[mode] = selected
        if len(grouped) != len(MODES) or not all(
                r["accuracy_passed"] for r in grouped["fine_oseen_projected"]):
            rows.append(dict(window=window, status="missing_qualified_baseline_or_control"))
            continue
        times = {mode: median(r["online_seconds"] for r in group) for mode, group in grouped.items()}
        deadline = times["fine_oseen_projected"]/minimum_speedup
        reserve = deadline-times["coarse_shared"]
        rows.append(dict(window=window, status="measured", median_s=times, target_s=deadline,
                         headroom_s=reserve, reserve_met=reserve >= minimum_reserve))
    return dict(windows=rows, advance_to_bounded_fit=all(r.get("reserve_met", False) for r in rows))


def write_seed_packet(path, fine, coarse):
    _save(path, times=fine["times"], **{f"{name}_{key}": seed[key]
          for name, seed in (("fine", fine), ("coarse", coarse)) for key in SEED_KEYS})


def read_seed_packet(path):
    with np.load(path, allow_pickle=False) as data:
        times = data["times"]
        seeds = [{key: data[f"{name}_{key}"] for key in SEED_KEYS} for name in ("fine", "coarse")]
    for seed in seeds:
        seed.update(start=int(seed["start"]), times=times)
    return seeds


def run_coarse_headroom(config_path, archive_root, output):
    start = perf_counter()
    config_path, archive_root, output = map(Path, (config_path, archive_root, output))
    digest = file_sha256(config_path)
    if config_path.with_suffix(".sha256").read_text().split() != [digest, config_path.name]:
        raise ValueError("headroom protocol checksum mismatch")
    config = json.loads(config_path.read_text())
    repeats = config["repeats"]
    if config["schema"] != 1 or not 2 <= repeats <= 6 or not 0 < config["minimum_closure_reserve_s"] < 1:
        raise ValueError("invalid bounded headroom protocol")
    if environment_manifest()["git_dirty"] is not False:
        raise ValueError("headroom replay requires committed source")
    screen = Path(__file__).resolve().parents[3]/"configs/experiments/flow_model_screen.json"
    protocol = json.loads(_verified(screen, config["screen_sha256"]).read_text())
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use a fresh output directory")
    metrics = dict(status="running", attempts=[])
    settings = dict(config, config_sha256=digest, runtime=_runtime_identity(),
                    archive_root=str(archive_root.resolve()), case="published DFG 2D-3")

    def record():
        return write_manifest(output/"manifest.json", settings, metrics, perf_counter()-start)

    record()
    try:
        meshes = []
        for level_key in ("fine_level", "coarse_level"):
            name = f"level{protocol[level_key]}_dt{protocol['reference_dt']:g}"
            meshes.append(_reference(archive_root/name/"trajectory.npz", config["reference_sha256"][name],
                                     protocol, level_key == "coarse_level"))
        (fine, fine_seeds), (coarse, coarse_seeds) = meshes
        case = CylinderFlowCase()
        monitor = ScreenChecks(taylor_hood_space(fine), case)
        metrics["meshes"] = {name: dict(quality=mesh_quality(mesh),
                                       velocity_dofs=2*len(taylor_hood_space(mesh).points),
                                       pressure_dofs=len(mesh.nodes))
                             for name, mesh in (("fine", fine), ("coarse", coarse))}
        for window, (fine_seed, coarse_seed) in enumerate(zip(fine_seeds, coarse_seeds, strict=True)):
            times, truth = fine_seed["times"], fine_seed["truth"]
            reference = [monitor.check(u, p, t) for t, u, p in zip(
                times, truth["velocity"], truth["pressure"], strict=True)]
            packet = output/f"window{window}_input.npz"
            write_seed_packet(packet, fine_seed, coarse_seed)
            for repeat in range(repeats):
                for mode in MODES if repeat % 2 == 0 else reversed(MODES):
                    tick = perf_counter()
                    dest = output/f"window{window}_{mode}_{repeat}.npz"
                    try:
                        fs, cs = read_seed_packet(packet)
                        input_s = perf_counter()-tick
                        coarse_arm = mode != "fine_oseen_projected"
                        row, fields = _run_arm("coarse_native" if coarse_arm else mode, case, fine, coarse,
                            fs, cs, protocol, dest, None, coarse_transfer=(
                                velocity_pressure_interpolators if mode == "coarse_shared" else None))
                        row.update(online_seconds=row["online_seconds"]+input_s, input_read_s=input_s)
                        row.update(evaluate_flow(monitor, times, fields, truth, row["diagnostics"], reference,
                                                 protocol))
                    except Exception as exc:
                        row = dict(status="failed", accuracy_passed=False, reason=f"{type(exc).__name__}: {exc}",
                                   elapsed_until_failure_s=perf_counter()-tick)
                    metrics["attempts"].append(dict(row, mode=mode, window=window, repeat=repeat, times=times.tolist()))
                    record()
        metrics["gate"] = closure_headroom(metrics["attempts"], repeats, protocol["minimum_speedup"],
                                            config["minimum_closure_reserve_s"])
        metrics["status"] = "preflight_complete"
        return record()
    except Exception as exc:
        metrics.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        record()
        raise
