"""Store sparse previous-step evidence beside an immutable native reference.

No installation method. The historical solver remains the exclusive restart authority.
"""

from pathlib import Path

import numpy as np

from .dataset import RESERVE, open_reference
from .geometry import check
from .records import array, inspect, key, seal, stage

SCHEMA = "previous-velocity/1"


def _contract(series, index, previous_step, controller, source_seal):
    step = series.diagnostics[index]["step"]
    dt = series.meta["run"]["dt"]
    check(
        type(previous_step) is int and previous_step == step - 1,
        "BDF2 requires the preceding physical step",
    )
    check(
        isinstance(controller, dict)
        and controller.get("next") == "BDF2"
        and controller.get("refresh_next") is True,
        "unverified continuation point",
    )
    return dict(
        schema=SCHEMA,
        reference_id=series.reference_id,
        step=step,
        previous_step=previous_step,
        time=step * dt,
        previous_time=previous_step * dt,
        source_seal=key(source_seal),
        mesh_id=series.meta["mesh_id"],
        solver_id=series.meta["solver_id"],
        trajectory_id=series.meta["trajectory_id"],
        controller=controller,
        restart=False,
    )


def preserve(
    root, receipt, index, previous_step, older, controller, source_seal, reserve=RESERVE
):
    series = open_reference(root, **receipt)
    record = _contract(series, index, previous_step, controller, source_seal)
    check(
        older.dtype == np.float64
        and older.shape == series.graph["velocity_points"].shape
        and np.isfinite(older).all(),
        "invalid FP64 previous velocity",
    )
    target = Path(root) / "checkpoints" / series.reference_id / str(record["step"])
    with stage(target, older.nbytes, reserve) as folder:
        np.save(folder / "older.npy", np.ascontiguousarray(older), allow_pickle=False)
        return seal(folder, record)


def verify_history(root, receipt, index, pin, controller, source_seal):
    series = open_reference(root, **receipt)
    step = series.diagnostics[index]["step"]
    path = Path(root) / "checkpoints" / series.reference_id / str(step)
    record = inspect(path, pin, SCHEMA, {"older.npy"})
    check(
        record
        == _contract(series, index, step - 1, controller, source_seal)
        | dict(files=record["files"]),
        "history provenance or controller mismatch",
    )
    old = array(path / "older.npy", series.graph["velocity_points"].shape, np.float64)
    check(np.isfinite(old).all(), "nonfinite history")
    return record
