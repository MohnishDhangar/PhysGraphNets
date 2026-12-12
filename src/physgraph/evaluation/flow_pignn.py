"""Physical-time scoring and accuracy-first paired latency gates."""
from statistics import median

import numpy as np

from physgraph.evaluation.flow_model_screen import score_screen
from physgraph.fem.flow_transfer import field_mass


def evaluate_flow(monitor, times, prediction, truth, diagnostics, reference_diagnostics, limits):
    times = np.asarray(times)
    for rows in (diagnostics, reference_diagnostics):
        if not np.array_equal(times, [row["time"] for row in rows]):
            raise ValueError("scoring requires the same physical times")
    for name in ("velocity", "pressure"):
        if (prediction[name].shape != truth[name].shape or len(truth[name]) != len(times)
                or not np.isfinite(prediction[name]).all() or not np.isfinite(truth[name]).all()):
            raise ValueError("invalid native prediction or reference samples")
    result = score_screen(monitor.space, monitor.case, prediction, truth, diagnostics,
                          reference_diagnostics, limits)
    per_time = {}
    for name, degree in (("velocity", 2), ("pressure", 1)):
        mass = field_mass(monitor.space, degree)
        rows = []
        for actual, reference in zip(prediction[name], truth[name], strict=True):
            delta = actual-reference
            absolute = float(np.sqrt(np.sum(delta*(mass @ delta))))
            norm = float(np.sqrt(np.sum(reference*(mass @ reference))))
            rows.append(dict(absolute=absolute, relative=absolute/norm if norm else None))
        per_time[name] = rows
    return dict(result, per_time=per_time)


def summarize_attempts(attempts, numerical, learned, repeats, windows, minimum):
    ranking = {}
    for mode in (*numerical, *learned):
        rows = [a for a in attempts if a["mode"] == mode]
        expected = [(i, r) for i in range(windows) for r in range(repeats)]
        complete = (sorted((a["window"], a["repeat"]) for a in rows) == expected
                    and all(a["status"] == "completed" for a in rows))
        ranking[mode] = dict(complete=complete, accuracy_passed=complete and
                             all(a["accuracy_passed"] for a in rows))
        if complete:
            ranking[mode]["median_seconds"] = [
                median(a["online_seconds"] for a in rows if a["window"] == i) for i in range(windows)]
    baselines = [min((m for m in numerical if ranking[m]["accuracy_passed"]),
                     key=lambda m: ranking[m]["median_seconds"][i], default=None) for i in range(windows)]
    for mode in learned:
        entry = ranking[mode]
        entry["advances"] = False
        if entry["accuracy_passed"] and all(baselines):
            ratios = [ranking[m]["median_seconds"][i]/entry["median_seconds"][i]
                      for i, m in enumerate(baselines)]
            entry.update(speedup=ratios, advances=min(ratios) >= minimum)
    return dict(ranking=ranking, baseline_by_window=baselines,
                advanced=[m for m in learned if ranking[m]["advances"]])
