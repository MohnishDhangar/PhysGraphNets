"""Bounded derivative-free fit through repeated numerical rollouts."""
import numpy as np
from scipy.optimize import minimize


def fit_rollout_weights(score, *, bound, evaluations):
    if not 0 < bound <= 1 or not 8 <= evaluations <= 40:
        raise ValueError("invalid coarse closure optimizer budget")
    trials = []
    best = None

    def objective(weights):
        nonlocal best
        values = weights.tolist()
        try:
            loss, details = score(weights)
            if not np.isfinite(loss):
                raise FloatingPointError("nonfinite rollout loss")
            row = dict(status="completed", weights=values, loss=float(loss), diagnostics=details)
            if best is None or loss < best["loss"]:
                best = row
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            row = dict(status="failed", weights=values, reason=f"{type(exc).__name__}: {exc}")
        trials.append(row)
        return row.get("loss", 1e12)

    result = minimize(objective, np.zeros(3), method="Powell", bounds=[(-bound, bound)]*3,
                      options=dict(maxfev=evaluations, xtol=.01, ftol=.001))
    if not trials or trials[0]["status"] != "completed" or best is None:
        raise RuntimeError("zero-closure training control failed")
    return dict(best_weights=best["weights"], training_loss=best["loss"],
                zero_training_loss=trials[0]["loss"], trials=trials,
                optimizer=dict(success=bool(result.success), message=str(result.message),
                               evaluations=int(result.nfev)))
