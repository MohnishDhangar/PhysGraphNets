"""Replay pinned bounded flow training and independent common-mesh comparisons."""
from dataclasses import asdict
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from physgraph.datasets.flow_pignn import FlowMeshSample, FlowState, FlowTrajectory, identity, split_manifest
from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.evaluation.flow_pignn import evaluate_flow, summarize_attempts
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.experiments.flow_model_screen import _case, _read_seeds, _run_arm
from physgraph.fem.stokes import taylor_hood_space
from physgraph.io.flow_archive import _save
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.models.flow_pignn import FlowGraphBatch, FlowScales, MeshGraphFlowNet
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256
from physgraph.training.flow_pignn import TrainingConfig, train_flow

CONTROLS = ("persistence", "meshgraph", "coarse_native", "fine_oseen",
            "fine_oseen_projected", "fine_bdf2")
NUMERICAL = ("coarse_native", "fine_oseen", "fine_oseen_projected", "fine_bdf2")


def _verified(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"archive or config digest mismatch: {path}")
    return path


def _mesh(mesh, case):
    return FlowMeshSample(mesh, physical_id=identity(asdict(case)), length=case.height,
                          speed=case.peak_speed, viscosity=case.viscosity,
                          boundary_velocity=case.boundary_velocity)


def _reference(path, digest, protocol, coarse):
    _verified(path, digest)
    mesh, seeds = _read_seeds(path, protocol, coarse)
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
    return mesh, seeds


def _training_windows(path, info, protocol, frames, *, include_exact_startup=False):
    _verified(path, info["sha256"])
    case = _case(info["case"])
    mesh = _mesh(cylinder_flow_mesh(case, protocol["fine_level"]), case)
    dt = protocol["sample_dt"]
    with np.load(path, allow_pickle=False) as data:
        for key, expected in (("velocity_points", mesh.space.points), ("velocity_connectivity", mesh.space.cells),
                              ("triangles", mesh.space.mesh.triangles), ("pressure_points", mesh.space.mesh.nodes)):
            if not np.array_equal(data[key], expected):
                raise ValueError(f"training archive native ordering mismatch: {key}")
        packed, times = data["states"], data["times"]
    if (packed.shape != (info["frames"], 2, mesh.nu, 3) or
            times.shape != (info["frames"],) or not np.isfinite(times).all()):
        raise ValueError("historical training pair layout mismatch")
    ticks = np.rint(times/dt).astype(int)
    if not np.allclose(ticks*dt, times, rtol=0, atol=1e-13) or np.any(np.diff(ticks) <= 0):
        raise ValueError("training archive time mismatch")
    native = {}
    for k, pair in zip(ticks, packed, strict=True):
        for step, state in zip((k-1, k), pair, strict=True):
            if step in native and not np.array_equal(native[step], state):
                raise ValueError("conflicting training states at one physical time")
            native[step] = state
    result = []
    for left, right in protocol["training_intervals"]:
        first = next(step for step in sorted(native) if left < step*dt <= right)
        if include_exact_startup and left == 0:
            if first != 1 or np.any(mesh.trace(0.)):
                raise ValueError("archive does not support the exact cylinder zero initial state")
            # The cylinder starts at rest. No solved P1 pressure exists at t=0.
            first = 0
        steps = range(first, first+frames)
        if max(steps)*dt > right:
            raise ValueError("training budget crosses archived interval")
        states = tuple(FlowState(k*dt, native[k][:, :2], native[k][:mesh.np, 2], "zero_outlet")
                       if k else FlowState(0., np.zeros((mesh.nu, 2)), None, "zero_outlet")
                       for k in steps)
        result.append(FlowTrajectory(mesh, states, info["sha256"]))
    return result


@torch.inference_mode()
def _graph_request(path, digest, mesh, case, seed, output, *, worker=None):
    start = perf_counter()
    if worker is None:
        _verified(path, digest)
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        if ckpt["schema"] != 1 or identity(ckpt["scales"]) != ckpt["scale_sha256"]:
            raise ValueError("invalid checkpoint schema or scale fingerprint")
        config = ckpt["training_config"]
        model = MeshGraphFlowNet(config["width"], config["depth"])
        model.load_state_dict(ckpt["model"])
        model.eval()
        loaded = perf_counter()
        graph = FlowGraphBatch(mesh, FlowScales(**ckpt["scales"]), "zero_outlet")
        monitor = ScreenChecks(mesh.space, case)
        worker = model, graph, monitor
    else:
        loaded = start
    model, graph, monitor = worker
    # Preserve the historical cross-scheme replay explicitly. This is a
    # diagnostic of the old model, not an admissible same-scheme input.
    u, p = graph.tensors(seed, diagnostic_cross_datum=True)
    setup = perf_counter()
    u_rows, p_rows, diagnostics = [], [], []
    solve = checks = 0.
    previous = seed.time
    for time in output[1]:
        tick = perf_counter()
        u, p = model(graph, u, p, float(time), float(time)-previous)
        solve += perf_counter()-tick
        tick = perf_counter()
        state = graph.state(float(time), u, p)
        mesh.validate(state)
        u_rows.append(state.velocity)
        p_rows.append(state.pressure)
        diagnostics.append(monitor.check(state.velocity, state.pressure, time))
        checks += perf_counter()-tick
        previous = float(time)
    tick = perf_counter()
    prediction = dict(velocity=np.asarray(u_rows), pressure=np.asarray(p_rows))
    _save(output[0], **prediction, velocity_times=output[1], pressure_times=output[1])
    return (dict(status="completed", online_seconds=perf_counter()-start,
                 stages=dict(checkpoint_load=loaded-start, graph_map_and_monitor=setup-loaded,
                             forward=solve, checks=checks, output=perf_counter()-tick,
                             projection=0., fallback=0.), diagnostics=diagnostics,
                 archive_bytes=output[0].stat().st_size,
                 peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
            prediction, worker)


def run_flow_pignn_dev(config_path, archive_root, fixture_root, output):
    start = perf_counter()
    config_path, archive_root, fixture_root, output = map(Path, (config_path, archive_root, fixture_root, output))
    digest = file_sha256(config_path)
    _verified(config_path, config_path.with_suffix(".sha256").read_text().split()[0])
    config = json.loads(config_path.read_text())
    screen = Path(__file__).resolve().parents[3]/"configs/experiments/flow_model_screen.json"
    protocol = json.loads(_verified(screen, config["historical_screen_sha256"]).read_text())
    smoke = config["smoke"]
    if (config["schema"] != 1 or not 1 <= smoke["steps_per_window"] <= 8 or not 1 <= smoke["repeats"] <= 2
            or not 1 <= smoke["core"]["epochs"] <= 3 or not 3 <= smoke["training_frames_per_window"] <= 8
            or not 1 <= smoke["max_seconds"] <= 300
            or any(not 1 <= arm["unroll_steps"] <= 4 for arm in smoke["arms"].values())):
        raise ValueError("configuration exceeds M1 smoke scope")
    deadline = start + smoke["max_seconds"]
    launch = environment_manifest()
    if launch["git_dirty"] is not False:
        raise ValueError("commit source before launching the pinned smoke")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use a fresh output directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    settings = dict(config, config_sha256=digest, runtime=_runtime_identity(),
                    archive_root=str(archive_root.resolve()), fixture_root=str(fixture_root.resolve()))
    metrics = dict(status="running", attempts=[], persistent_replays=[], training={}, fixtures=[])

    def record():
        manifest = write_manifest(output/"manifest.json", settings, metrics, perf_counter()-start)
        if manifest["source_sha256"] != launch["source_sha256"]:
            raise RuntimeError("source changed during smoke")
        return manifest

    try:
        paths = [archive_root/f"level{protocol[key]}_dt{protocol['reference_dt']:g}"/"trajectory.npz"
                 for key in ("fine_level", "coarse_level")]
        data = []
        tick = perf_counter()
        for i, path in enumerate(paths):
            data.append(_reference(path, config["reference_sha256"][path.parent.name], protocol, bool(i)))
        metrics["offline_reference_read_seconds"] = perf_counter()-tick
        (fine, seeds), (coarse, coarse_seeds) = data
        case = CylinderFlowCase()
        mesh = _mesh(fine, case)
        _save(output/"mesh.npz", nodes=fine.nodes, triangles=fine.triangles,
              boundary_edges=fine.boundary_edges, boundary_edge_tags=fine.boundary_edge_tags,
              velocity_points=mesh.space.points, velocity_connectivity=mesh.space.cells)
        metrics["online_timing_scope"] = ("prepared archive input packet through native field output; "
            "benchmark reference extraction and scoring are offline")
        metrics["p95"] = None
        metrics["p95_reason"] = "two paired repeats per window are insufficient"
        monitor = ScreenChecks(mesh.space, case)
        prior = _verified(fixture_root/"meshgraph.pt", config["prior_checkpoint_sha256"])
        groups = []
        for info in config["fixtures"]:
            tick = perf_counter()
            path = fixture_root/info["file"]
            groups.append(_training_windows(path, info, protocol, smoke["training_frames_per_window"]))
            metrics["fixtures"].append(dict(info, bytes=path.stat().st_size, read_seconds=perf_counter()-tick))
        train, validation = (groups[config["identity_split"][key]] for key in ("training_fixture", "validation_fixture"))
        windows = []
        for seed in seeds:
            n = smoke["steps_per_window"]
            seed["times"] = seed["times"][:n]
            seed["truth"] = {k: v[:n] for k, v in seed["truth"].items()}
            t0 = seed["start"]*protocol["reference_dt"]
            initial = FlowState(t0, seed["previous"], seed["prior"] if t0 else None, "natural_traction")
            target = tuple(FlowState(t, u, p, "natural_traction") for t, u, p in zip(
                seed["times"], seed["truth"]["velocity"], seed["truth"]["pressure"], strict=True))
            windows.append(FlowTrajectory(mesh, (initial, *target),
                                          config["reference_sha256"][paths[0].parent.name]))
        split = split_manifest(train, validation, test=windows)
        (output/"split.json").write_text(json.dumps(split, indent=2)+"\n")
        metrics.update(split_sha256=split["sha256"], mesh=mesh.quality,
                       dofs=dict(velocity=2*mesh.nu, pressure=mesh.np))
        record()
        for mode, arm in smoke["arms"].items():
            tick = perf_counter()
            try:
                ckpt = train_flow(train, validation, TrainingConfig(**(smoke["core"] | arm)),
                                  split=split, deadline=deadline)
                path = output/f"{mode}.pt"
                torch.save(ckpt, path)
                metrics["training"][mode] = dict(status="completed", sha256=file_sha256(path),
                    **{key: ckpt[key] for key in ("history", "parameters", "scale_sha256", "best_epoch")})
            except Exception as exc:
                metrics["training"][mode] = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
            metrics["training"][mode]["seconds"] = perf_counter()-tick
            record()
        for i, (seed, coarse_seed, window) in enumerate(zip(seeds, coarse_seeds, windows, strict=True)):
            times, truth = seed["times"], seed["truth"]
            reference = [monitor.check(s.velocity, s.pressure, s.time) for s in window.frames[1:]]
            inputs = ("start", "previous", "older", "prior")
            packet = output/f"window{i}_inputs.npz"
            _save(packet, times=times, **{f"{prefix}_{key}": state[key]
                   for prefix, state in (("fine", seed), ("coarse", coarse_seed)) for key in inputs})
            modes = (*CONTROLS, *smoke["arms"])
            for repeat in range(smoke["repeats"]):
                for mode in modes if repeat % 2 == 0 else reversed(modes):
                    tick = perf_counter()
                    path = output/f"window{i}_{mode}_{repeat}.npz"
                    try:
                        if perf_counter() >= deadline:
                            raise TimeoutError("smoke deadline before request")
                        with np.load(packet, allow_pickle=False) as arrays:
                            requests = [{key: arrays[f"{prefix}_{key}"] for key in inputs}
                                        for prefix in ("fine", "coarse")]
                            requested_times = arrays["times"]
                        input_seconds = perf_counter()-tick
                        fine_input, coarse_input = requests
                        for request in requests:
                            request["start"] = int(request["start"])
                            request["times"] = requested_times
                        if mode in CONTROLS:
                            row, pred = _run_arm(mode, case, fine, coarse, fine_input, coarse_input, protocol,
                                                  path, prior if mode == "meshgraph" else None)
                        else:
                            training = metrics["training"][mode]
                            if training["status"] != "completed":
                                raise RuntimeError("training failed")
                            initial = window.frames[0]
                            state = FlowState(initial.time, fine_input["previous"],
                                fine_input["prior"] if initial.pressure is not None else None, initial.pressure_datum)
                            args = (output/f"{mode}.pt", training["sha256"], mesh, case, state)
                            row, pred, worker = _graph_request(*args, (path, times))
                            if repeat == 0:
                                warmed, warm_pred, _ = _graph_request(*args,
                                    (output/f"window{i}_{mode}_warm.npz", times), worker=worker)
                                warm_metrics = evaluate_flow(monitor, times, warm_pred, truth,
                                                             warmed["diagnostics"], reference, protocol)
                                metrics["persistent_replays"].append(dict(warmed, **warm_metrics,
                                                                         window=i, mode=mode))
                        row["online_seconds"] += input_seconds
                        row["input_read_seconds"] = input_seconds
                        row.update(evaluate_flow(monitor, times, pred, truth, row["diagnostics"], reference, protocol))
                    except Exception as exc:
                        row = dict(status="failed", reason=f"{type(exc).__name__}: {exc}",
                                   elapsed_until_failure_s=perf_counter()-tick)
                    metrics["attempts"].append(dict(row | dict(window=i, repeat=repeat, mode=mode,
                        requested_steps=len(times), actual_steps=len(row.get("diagnostics", [])))))
                    record()
        metrics.update(summarize_attempts(metrics["attempts"], NUMERICAL,
            ("meshgraph", *smoke["arms"]), smoke["repeats"], len(windows), protocol["minimum_speedup"]))
        metrics["status"] = ("bounded_screen_complete" if
            all(row["status"] == "completed" for row in metrics["attempts"]) else "bounded_screen_incomplete")
        return record()
    except Exception as exc:
        metrics.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        record()
        raise
