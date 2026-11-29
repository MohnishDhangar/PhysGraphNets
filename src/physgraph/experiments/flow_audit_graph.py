"""Controlled inference, pressure interventions, and FE gradient probes."""
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from physgraph.datasets.flow_pignn import FlowState, split_manifest
from physgraph.evaluation.flow_failure_audit import FrameAudit
from physgraph.evaluation.flow_pignn import evaluate_flow
from physgraph.experiments.flow_pignn_dev import _mesh, _verified
from physgraph.models.flow_pignn import FlowGraphBatch, FlowScales, MeshGraphFlowNet
from physgraph.training.flow_pignn import FlowLoss, TrainingConfig, train_flow


def history(seed, dt):
    t0 = seed["start"]*dt
    return (FlowState(t0, seed["previous"], seed["prior"] if t0 else None, "natural_traction"),
            *(FlowState(float(t), u, p, "natural_traction") for t, u, p in zip(
                seed["times"], seed["truth"]["velocity"], seed["truth"]["pressure"], strict=True)))


def load_graph(path, digest, mesh):
    tick = perf_counter()
    ckpt = torch.load(_verified(path, digest), weights_only=True, map_location="cpu")
    cfg = ckpt["training_config"]
    model = MeshGraphFlowNet(cfg["width"], cfg["depth"])
    model.load_state_dict(ckpt["model"])
    loaded = perf_counter()
    graph = FlowGraphBatch(mesh, FlowScales(**ckpt["scales"]), "zero_outlet")
    return model.eval(), graph, dict(checkpoint_load_s=loaded-tick, graph_prepare_s=perf_counter()-loaded,
                                     scales=ckpt["scales"], training_config=cfg)


@torch.no_grad()
def graph_window(model, graph, frames, audit, protocol, mode):
    u, p = graph.tensors(frames[0], diagnostic_cross_datum=True)
    result, us, ps, forward = [], [], [], []
    start = perf_counter()
    for a, target in zip(frames, frames[1:]):
        if mode in ("teacher_forced", "exact_reference"):
            u, p = graph.tensors(a, diagnostic_cross_datum=True)
        prev_u = u.numpy()
        dt = target.time-a.time
        trace = torch.tensor(graph.mesh.trace(target.time))
        tick = perf_counter()
        if mode in ("teacher_forced", "autonomous"):
            u, p = model(graph, u, p, target.time, dt)
        elif mode == "exact_reference":
            u, p = graph.tensors(target, diagnostic_cross_datum=True)
        elif mode == "persistence":
            u = torch.where(graph.fixed[:, None], trace, u)
            if p is None:
                p = torch.zeros(graph.mesh.np, dtype=u.dtype)
        else:
            raise ValueError("unknown graph audit mode")
        forward.append(perf_counter()-tick)
        us.append(u.numpy())
        ps.append(p.numpy())
        result.append(audit.frame(target.time, us[-1], ps[-1], target.velocity, target.pressure,
                                  previous=prev_u, target_previous=a.velocity))
    elapsed = perf_counter()-start
    times = [frame.time for frame in frames[1:]]
    references = [audit.monitor.check(t.velocity, t.pressure, t.time) for t in frames[1:]]
    truth = dict(velocity=np.asarray([t.velocity for t in frames[1:]]),
                 pressure=np.asarray([t.pressure for t in frames[1:]]))
    v = np.array([np.linalg.norm(audit.weak_vector(frames[0].velocity)), *[r["weak_divergence"] for r in result]])
    fit = np.polyfit(np.arange(len(v)), v, 1)
    error = sum((v-np.polyval(fit, np.arange(len(v))))**2)
    centered = sum((v-v.mean())**2)
    return dict(mode=mode, frames=result, forward_s=forward, audit_and_diagnostics_s=elapsed-sum(forward),
                divergence_slope_per_step=float(fit[0]),
                divergence_linear_r2=float(1-error/centered) if centered else None,
                aggregate=evaluate_flow(audit.monitor, times, dict(velocity=np.asarray(us), pressure=np.asarray(ps)),
                                        truth, result, references, protocol))


def input_interventions(model, graph, audit, frames, *, profile=False):
    first, target = frames[:2]
    u, raw = graph.tensors(first, diagnostic_cross_datum=True)
    dt = target.time-first.time
    if raw is None:
        options = {"absent": None, "zero_available_placebo": torch.zeros(graph.mesh.np, dtype=u.dtype)}
    else:
        options = dict(natural_raw=raw, node_pinned=raw.masked_fill(graph.outlet, 0.),
                       outlet_mean_shift=raw-raw[graph.outlet].mean())
    rows = []
    with torch.no_grad():
        for label, p in options.items():
            trace = torch.tensor(graph.mesh.trace(target.time))
            features = graph.features(u, p, trace, dt)
            output = model(graph, u, p, target.time, dt)
            rows.append(dict(input=label, features_p1_availability=bool(features[:graph.mesh.np, 10].all()),
                input_pressure=audit.pressure_profile(p.numpy() if p is not None else None),
                frame=audit.frame(target.time, *(x.numpy() for x in output), target.velocity, target.pressure,
                                  previous=first.velocity, target_previous=first.velocity)))

        raw_derivative = []
        handle = model.velocity.register_forward_hook(lambda _m, _input, result: raw_derivative.append(result))
        identity_u, _ = model(graph, u, raw, first.time, 0.)
        checks = []
        for step in (dt/2, dt, dt*2):
            predicted_u, _ = model(graph, u, raw, first.time+step, step)
            free = ~graph.fixed
            derivative = (graph.mesh.speed/graph.mesh.length)*graph.uscale*raw_derivative[-1]
            reconstruction = u+step*derivative
            checks.append(dict(dt=step, max_update_reconstruction_error=float(
                (predicted_u[free]-reconstruction[free]).abs().max()),
                derivative_l2=audit.velocity_norm(derivative.detach().numpy())))
        handle.remove()
        timing = None
        if profile:
            timing = {"persistent_threads": {}}
            for threads in (1, 2, 4):
                torch.set_num_threads(threads)
                model(graph, u, raw, target.time, dt)
                durations = []
                for _ in range(3):
                    tick = perf_counter()
                    model(graph, u, raw, target.time, dt)
                    durations.append(perf_counter()-tick)
                timing["persistent_threads"][threads] = durations
            torch.set_num_threads(1)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                        profile_memory=True) as profiler:
                model(graph, u, raw, target.time, dt)
            timing["operators"] = [dict(name=e.key, self_cpu_us=e.self_cpu_time_total,
                                       self_cpu_memory_bytes=e.self_cpu_memory_usage, calls=e.count)
                                   for e in sorted(profiler.key_averages(),
                                                   key=lambda e: e.self_cpu_time_total, reverse=True)[:10]]
    return dict(inputs=rows, dt_reconstruction=checks,
                zero_dt_max_error=float((identity_u-u).abs().max()), timings=timing)


def gradient_probe(model, graph, audit, frames):
    first, target = frames[:2]
    u, p = graph.tensors(first, diagnostic_cross_datum=True)
    next_u, next_p = model(graph, u, p, target.time, target.time-first.time)
    loss = FlowLoss(graph, True)
    outputs = loss(next_u, next_p, *graph.tensors(target, diagnostic_cross_datum=True))
    parameters = list(model.parameters())
    rows = {}
    for name, term, weight in zip(("velocity", "pressure", "divergence"), outputs, (1., 1., .1), strict=True):
        gradients = torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
        norm = float(torch.stack([g.square().sum() for g in gradients if g is not None]).sum().sqrt())
        rows[name] = dict(value=float(term.detach()), gradient_norm=norm, weight=weight,
                          weighted_gradient_norm=weight*norm)
    independent = audit.monitor.check(next_u.detach().numpy(), next_p.detach().numpy(), target.time)["weak_divergence"]
    derived = float(outputs[2].detach().sqrt())*np.sqrt(loss.area)*loss.uscale/loss.length
    return dict(components=rows, screen_weak_divergence=independent, recovered_weak_divergence=derived,
                absolute_difference=abs(independent-derived))


def graph_audit(config, directory, case, mesh, seeds, protocol, groups):
    start = perf_counter()
    mesh = _mesh(mesh, case)
    audit = FrameAudit(mesh.space, case)
    frames = [history(seed, protocol["reference_dt"]) for seed in seeds]
    rows = dict(initializations=[audit.frame(s[0].time, s[0].velocity, s[0].pressure,
                                             s[0].velocity, s[0].pressure) for s in frames], models={})
    rows["fitting_data"] = {role: [dict(times=[f.time for f in t.frames],
        pressure_present=[f.pressure is not None for f in t.frames], pressure_datum=t.frames[0].pressure_datum,
        initial_pressure=FrameAudit(t.mesh.space, target_case).pressure_profile(t.frames[0].pressure))
        for t in trajectories] for role, (target_case, trajectories) in groups.items()}
    for name, digest in config["m1_checkpoints"].items():
        model, graph, setup = load_graph(directory/f"{name}.pt", digest, mesh)
        rows["models"][name] = dict(setup=setup, windows=[dict(
            modes=[graph_window(model, graph, series, audit, protocol, mode)
                   for mode in ("teacher_forced", "autonomous")],
            inputs=input_interventions(model, graph, audit, series, profile=name == "teacher" and i == 0),
            gradient=gradient_probe(model, graph, audit, series))
            for i, series in enumerate(frames)])
    model, graph, _ = load_graph(directory/"teacher.pt", config["m1_checkpoints"]["teacher"], mesh)
    for parameter in model.parameters():
        parameter.data.zero_()
    rows["controls"] = [[dict(graph_window(model, graph, series, audit, protocol, mode),
                             mode="zero_model" if mode == "autonomous" else mode)
                         for mode in ("autonomous", "persistence", "exact_reference")] for series in frames]
    rows["elapsed_s"] = perf_counter()-start
    return rows


def startup_ablation(groups, mesh, case, seed, protocol, settings, historical_checkpoint, output):
    """Keep the same seed, training windows and update count. Replace the last startup frame by t=0."""
    train, val = [groups[role][1] for role in ("training", "validation")]
    split = split_manifest(train, val)
    cfg = TrainingConfig(epochs=settings["epochs"], seed=settings["seed"], unroll_steps=settings["unroll"])
    results = {}
    frames = history(seed, protocol["reference_dt"])
    audit = FrameAudit(mesh.space, case)
    for name, training in (("archived_coverage", train), ("include_unsolved_initial_pressure", groups["fixed"][1])):
        tick = perf_counter()
        checkpoint = train_flow(training, val, cfg, split=split_manifest(training, val))
        model = MeshGraphFlowNet(cfg.width, cfg.depth)
        model.load_state_dict(checkpoint["model"])
        graph = FlowGraphBatch(mesh, FlowScales(**checkpoint["scales"]))
        path = output/f"{name}.pt"
        torch.save(checkpoint, path)
        results[name] = dict(config=asdict(cfg), history=checkpoint["history"],
            split=split if name == "archived_coverage" else split_manifest(training, val),
            checkpoint_matches_historical=all(torch.equal(v, historical_checkpoint["model"][k])
                                               for k, v in checkpoint["model"].items()),
            fit_and_save_s=perf_counter()-tick, preparation=dict(scales=checkpoint["scales"]),
            modes=[graph_window(model.eval(), graph, frames, audit, protocol, mode)
                   for mode in ("teacher_forced", "autonomous")])
    return results
