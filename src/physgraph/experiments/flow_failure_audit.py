"""Replay pinned graph and coarse experiments, then trace causal failures."""
from pathlib import Path
from statistics import median
from time import perf_counter
import json
import traceback

import numpy as np
import torch

from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.experiments.flow_audit_coarse import coarse_audit
from physgraph.experiments.flow_audit_graph import graph_audit, startup_ablation
from physgraph.experiments.flow_coarse_headroom import read_seed_packet, write_seed_packet
from physgraph.experiments.flow_model_screen import _case, _initial_pressure, _read_seeds, _run_arm, _solver
from physgraph.experiments.flow_pignn_dev import _mesh, _reference, _training_windows, _verified
from physgraph.evaluation.flow_failure_audit import FrameAudit
from physgraph.evaluation.flow_pignn import evaluate_flow
from physgraph.fem.flow_transfer import velocity_pressure_interpolators
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.velocity_projection import DiagonalMassVelocityProjection, PrescribedTraceVelocityProjection
from physgraph.io.flow_archive import _save
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256


def _historical(config, checkout):
    ledgers = {}
    for role, pin in config["historical_manifests"].items():
        path = _verified(checkout/pin["path"], pin["sha256"])
        ledger = json.loads(path.read_text())
        if (ledger["code_revision"] != pin["code_revision"] or
                ledger["source_sha256"] != pin["source_sha256"] or
                ledger["config"]["config_sha256"] != pin["config_sha256"] or
                ledger["metrics"]["status"] != "bounded_screen_complete"):
            raise ValueError(f"{role} ledger provenance mismatch")
        ledgers[role] = ledger
    return ledgers


def restoration_benchmark(fine, coarse, fine_seeds, coarse_seeds, protocol, output, repeats):
    """Cold deployable coarse requests with and without an output-only projection."""
    case = CylinderFlowCase()
    monitor = FrameAudit(taylor_hood_space(fine), case).monitor
    rows = []
    for window, (fine_seed, coarse_seed) in enumerate(zip(fine_seeds, coarse_seeds, strict=True)):
        packet = output/f"window{window}_audit_seed.npz"
        write_seed_packet(packet, fine_seed, coarse_seed)
        times, truth = fine_seed["times"], fine_seed["truth"]
        refs = [monitor.check(u,p,t) for t,u,p in zip(times,truth["velocity"],truth["pressure"],strict=True)]
        for repeat in range(repeats):
            modes = ("none", "consistent", "diagonal", "fine_projected")
            for projection in modes if repeat % 2 == 0 else reversed(modes):
                tick = perf_counter()
                try:
                    fs,cs = read_seed_packet(packet)
                    input_s = perf_counter()-tick
                    dest = output/f"window{window}_{projection}_{repeat}.npz"
                    mode = "fine_oseen_projected" if projection == "fine_projected" else "coarse_native"
                    choice = projection if projection in ("consistent","diagonal") else False
                    row, fields = _run_arm(mode, case, fine, coarse, fs, cs, protocol, dest, None,
                                           coarse_transfer=velocity_pressure_interpolators,
                                           coarse_output_projection=choice)
                    row.update(online_seconds=row["online_seconds"]+input_s, input_read_s=input_s,
                               fallback_s=0.)
                    score = perf_counter()
                    row.update(evaluate_flow(monitor, times, fields, truth, row["diagnostics"], refs, protocol),
                               reference_scoring_s=perf_counter()-score)
                except (RuntimeError, ValueError, FloatingPointError) as exc:
                    row = dict(status="failed", accuracy_passed=False, reason=f"{type(exc).__name__}: {exc}",
                               elapsed_s=perf_counter()-tick)
                rows.append(dict(row, window=window, repeat=repeat, projection=projection))
    return rows


def persistent_projection(fine, coarse, protocol, output, repeats):
    """One prepared worker, two independent histories, identical checks and output."""
    case = CylinderFlowCase()
    tick = perf_counter()
    space = taylor_hood_space(fine)
    monitor = FrameAudit(space, case).monitor
    monitor_s = perf_counter()-tick
    tick = perf_counter()
    solver = _solver(coarse, case, protocol["sample_dt"])
    solver_setup_s = perf_counter()-tick
    tick = perf_counter()
    pu, pp = velocity_pressure_interpolators(solver.space, space)
    transfer_setup_s = perf_counter()-tick
    tick = perf_counter()
    ids = np.concatenate(list(monitor.fixed.values()))
    projects = {"consistent":PrescribedTraceVelocityProjection(monitor.ops,ids)}
    setup_s = perf_counter()-tick
    tick = perf_counter()
    projects["diagonal"] = DiagonalMassVelocityProjection(monitor.ops,ids)
    diagonal_s = perf_counter()-tick
    rows = []
    stride = round(protocol["sample_dt"]/protocol["reference_dt"])
    refresh = round(protocol["factor_refresh_seconds"]/protocol["sample_dt"])
    for window in (0,1):
        for repeat in range(repeats):
            modes = ("none","consistent","diagonal")
            for projection in modes if repeat % 2 == 0 else reversed(modes):
                start = perf_counter()
                _, seed = read_seed_packet(output/f"window{window}_audit_seed.npz")
                solver.load_history(seed["start"]//stride,seed["previous"],seed["older"],
                                    _initial_pressure(solver,seed))
                input_s = perf_counter()-start
                velocity, pressure, diagnostics = [], [], []
                advance = reconstruct = project_s = checks = 0.
                for j,t in enumerate(seed["times"]):
                    tick = perf_counter()
                    solver.step(refresh_preconditioner=j % refresh == 0)
                    u, p = solver.fields()
                    advance += perf_counter()-tick
                    tick = perf_counter()
                    u, p = pu @ u, pp @ p
                    for tag, ids in monitor.fixed.items():
                        u[ids] = case.boundary_velocity[tag](space.points[ids],t)
                    reconstruct += perf_counter()-tick
                    if projection != "none":
                        tick = perf_counter()
                        u = projects[projection].project(u)
                        project_s += perf_counter()-tick
                    tick = perf_counter()
                    diagnostics.append(monitor.check(u,p,t))
                    checks += perf_counter()-tick
                    velocity.append(u)
                    pressure.append(p)
                tick = perf_counter()
                _save(output/f"persistent_{window}_{projection}_{repeat}.npz",velocity=velocity,pressure=pressure,
                      velocity_times=seed["times"],pressure_times=seed["times"])
                rows.append(dict(window=window, repeat=repeat, projection=projection, status="completed",
                    online_seconds=perf_counter()-start, input_and_reset_s=input_s, advance_s=advance,
                    reconstruct_s=reconstruct, project_s=project_s, checks_s=checks, output_s=perf_counter()-tick,
                    fallback_s=0., diagnostics=diagnostics))
    return dict(setup=dict(monitor_s=monitor_s, solver_s=solver_setup_s,
                            transfer_s=transfer_setup_s, projection_s=setup_s, diagonal_projection_s=diagonal_s), attempts=rows)


def run_flow_failure_audit(config_path, archive_root, fixture_root, output):
    start = perf_counter()
    config_path, archive_root, fixture_root, output = map(Path, (config_path, archive_root, fixture_root, output))
    sha = file_sha256(config_path)
    if config_path.with_suffix(".sha256").read_text().split() != [sha, config_path.name]:
        raise ValueError("audit protocol checksum mismatch")
    cfg = json.loads(config_path.read_text())
    expected = {"epochs": 2, "seed": 12, "frames": 6, "unroll": 1}
    if (cfg["schema"] != 1 or cfg["audit_steps"] != 8 or cfg["projection_repeats"] != 4 or
            cfg["correction_config"] != expected):
        raise ValueError("audit exceeds the declared bounded protocol")
    checkout = Path(__file__).resolve().parents[3]
    baseline = _historical(cfg, checkout)
    config_dir = checkout/"configs/experiments"
    protocol = json.loads(_verified(config_dir/"flow_model_screen.json",cfg["screen_sha256"]).read_text())
    m1 = json.loads(_verified(config_dir/"flow_pignn_dev_v1.json",
        cfg["historical_manifests"]["m1"]["config_sha256"]).read_text())
    weights_dir = (checkout/cfg["historical_manifests"]["coarse"]["path"]).parent
    graphs_dir = (checkout/cfg["historical_manifests"]["m1"]["path"]).parent
    launch = environment_manifest()
    if launch["git_dirty"] is not False:
        raise ValueError("commit audit code before running")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use a fresh audit output")
    settings = dict(cfg, config_sha256=sha, runtime=_runtime_identity(),
                    fixture_root=str(fixture_root.resolve()), archive_root=str(archive_root.resolve()),
                    ranking_scope="frozen prior benchmark only; interventions and oracle replay unranked")
    metrics = dict(status="running", locked_limits={key:protocol[key] for key in (
        "field_error_limit", "observable_error_limit", "max_boundary_error",
        "max_flux", "max_weak_divergence", "minimum_speedup")})

    def record():
        result = write_manifest(output/"manifest.json", settings, metrics, perf_counter()-start)
        if result["source_sha256"] != launch["source_sha256"]:
            raise RuntimeError("source changed during audit")
        return result

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        record()
        datasets = {}
        for key in ("fine", "coarse"):
            folder = f"level{protocol[key+'_level']}_dt{protocol['reference_dt']:g}"
            path = archive_root/folder/"trajectory.npz"
            datasets[key] = _reference(path,cfg["reference_sha256"][folder],protocol,key=="coarse")
            if key == "fine":
                _, fine_coarse_spacing = _read_seeds(path,protocol,True)
        (fine, fs), (coarse, cs) = (datasets[key] for key in ("fine","coarse"))
        case = CylinderFlowCase()
        metrics["archive_open_s"] = perf_counter()-start
        metrics["meshes"] = {key:_mesh(m,case).quality for key,m in (("fine",fine),("coarse",coarse))}
        checkpoint = _verified(weights_dir/"weights.json",cfg["closure_checkpoint_sha256"])
        metrics["coarse"] = coarse_audit(case,fine,coarse,fine_coarse_spacing,cs,protocol,
                                         json.loads(checkpoint.read_text()),cfg["projection_repeats"])
        oracle = metrics["coarse"]["windows"]
        metrics["oracle_passing_modes"] = sorted(set.intersection(*(
            {name for name,row in w["oracle"].items() if row["aggregate"]["accuracy_passed"]} for w in oracle)))
        metrics["oracle_passed"] = bool(metrics["oracle_passing_modes"])
        metrics["extra_closure_training"] = dict(status="skipped",
            reason=("no oracle representation passed both windows" if not metrics["oracle_passed"] else
                    "a passing oracle alone does not establish a deployment-compatible correction"))
        record()
        metrics["projection_cold"] = restoration_benchmark(fine,coarse,fs,cs,protocol,output,
                                                            cfg["projection_repeats"])
        metrics["projection_persistent"] = persistent_projection(fine,coarse,protocol,output,
                                                                   cfg["projection_repeats"])
        stage_gate = []
        for i in (0,1):
            controlled = [r for r in metrics["projection_cold"] if r["window"] == i and r["status"] == "completed"]
            fine_cold = [r for r in controlled if r["projection"] == "fine_projected" and r["accuracy_passed"]]
            diagonal_cold = [r for r in controlled if r["projection"] == "diagonal"]
            if len(fine_cold) != cfg["projection_repeats"] or len(diagonal_cold) != cfg["projection_repeats"]:
                stage_gate.append(dict(window=i,status="incomplete"))
                continue
            target = median(r["online_seconds"] for r in fine_cold)/protocol["minimum_speedup"]
            diagonal = median(r["online_seconds"] for r in diagonal_cold)
            stage_gate.append(dict(window=i,status="measured", target_s=target, diagonal_s=diagonal,
                                   headroom_s=target-diagonal))
        metrics["cold_continuity_preflight"] = stage_gate
        # Historical cold stages and persistent graph-worker replays remain intact.
        metrics["historical_m1"] = {key:baseline["m1"]["metrics"][key] for key in ("ranking","persistent_replays")}
        metrics["historical_closure"] = baseline["coarse"]["metrics"]["ranking"]
        record()
        groups = {}
        for role, index in m1["identity_split"].items():
            if role not in ("training_fixture", "validation_fixture"):
                continue
            info = m1["fixtures"][index]
            path = _verified(fixture_root/info["file"], cfg["fixture_sha256"][info["file"]])
            groups[role.split("_")[0]] = (_case(info["case"]), _training_windows(
                path, info, protocol, cfg["correction_config"]["frames"]))
        metrics["graph"] = graph_audit(cfg,graphs_dir,case,fine,fs,protocol,groups)
        record()
        info = m1["fixtures"][m1["identity_split"]["training_fixture"]]
        groups["fixed"] = (groups["training"][0], _training_windows(
            fixture_root/info["file"],info,protocol,cfg["correction_config"]["frames"],
            include_exact_startup=True))
        teacher = torch.load(_verified(graphs_dir/"teacher.pt",cfg["m1_checkpoints"]["teacher"]),
                             weights_only=True,map_location="cpu")
        metrics["graph_startup_ablation"] = startup_ablation(groups,_mesh(fine,case),case,fs[0],
            protocol,cfg["correction_config"],teacher,output)
        metrics["status"] = "audit_complete"
        return record()
    except Exception as exc:
        metrics.update(status="failed",reason=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
        record()
        raise
