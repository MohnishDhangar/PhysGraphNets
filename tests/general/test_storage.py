import numpy as np
import pytest

from physgraph.general.historical import split_witness
from physgraph.general.storage import benchmark, projection


def test_archive(tmp_path):
    x = np.random.default_rng(5).normal(size=(8, 16))
    b = benchmark(
        x,
        tmp_path,
        repeats=1,
        reserve=0,
        formats=("npy", "mmap", "chunk4", "npz", "frame_npz"),
    )
    assert b["results"]["mmap"]["max_abs_error"] == 0
    assert b["results"]["mmap"]["median"]["cpu_read_s"] >= 0
    assert b["results"]["chunk4"]["rows_quarantined"] == 4
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        benchmark(x, tmp_path, reserve=10**30)
    scenarios = projection()["history_every"]
    assert scenarios["5"]["trajectory_GB"] < scenarios["1"]["trajectory_GB"]
    assert scenarios["10"]["worst_replay_steps"] == 319
    with pytest.raises(ValueError):
        projection(history_mb=np.inf)


def test_legacy():
    records = split_witness()
    assert not records["rejected_geometry_split"]["passed"]
    assert len(records["geometry_grouped"]["audit"]["components"]) == 1
    assert records["diagnostic_mesh_only"]["audit"]["passed"]
