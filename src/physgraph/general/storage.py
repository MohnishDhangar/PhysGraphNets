"""Bounded warm-cache I/O benchmark. No writes to source or persistent field copies."""

import os
import shutil
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from .dataset import RESERVE
from .geometry import check
from .records import sha

FORMATS = ("npy", "mmap", "npz", "chunk4", "frame_npz", "hdf5", "hdf5_gzip", "zarr")


def _write(folder, kind, x):
    if kind in ("npy", "mmap"):
        np.save(folder / "fields.npy", x, allow_pickle=False)
    elif kind == "npz":
        np.savez_compressed(folder / "fields.npz", x=x)
    elif kind == "chunk4":
        for i in range(0, len(x), 4):
            np.save(folder / f"{i // 4}.npy", x[i : i + 4], allow_pickle=False)
    elif kind == "frame_npz":
        for i, row in enumerate(x):
            np.savez_compressed(folder / f"{i}.npz", x=row)
    elif kind in ("hdf5", "hdf5_gzip"):
        import h5py

        with h5py.File(folder / "fields.h5", "w") as f:
            f.create_dataset(
                "x",
                data=x,
                chunks=(1, x.shape[1]),
                compression="gzip" if kind == "hdf5_gzip" else None,
            )
    elif kind == "zarr":
        import zarr

        with zarr.config.set({"async.timeout": 15, "async.concurrency": 1}):
            store = zarr.open_array(
                str(folder),
                mode="w",
                shape=x.shape,
                chunks=(1, x.shape[1]),
                dtype="f8",
                zarr_format=3,
                config={"write_empty_chunks": True},
            )
            store[:] = x
    else:
        raise ValueError("unsupported storage format")
    for path in _files(folder):
        with path.open("rb") as stream:
            os.fsync(stream.fileno())


def _files(folder):
    return [p for p in folder.rglob("*") if p.is_file()]


def _read(folder, kind, i=None):
    if kind == "zarr":
        import zarr

        with zarr.config.set({"async.timeout": 15, "async.concurrency": 1}):
            z = zarr.open_array(str(folder), mode="r")
            return z[:] if i is None else z[i]
    if kind in ("npy", "mmap"):
        a = np.load(
            folder / "fields.npy",
            mmap_mode="r" if kind == "mmap" else None,
            allow_pickle=False,
        )
        return a if i is None else a[i]
    if kind == "npz":
        with np.load(folder / "fields.npz", allow_pickle=False) as f:
            return f["x"] if i is None else f["x"][i]
    if kind == "chunk4":
        return np.load(folder / f"{i // 4}.npy", mmap_mode="r", allow_pickle=False)[
            i % 4
        ]
    if kind == "frame_npz":
        with np.load(folder / f"{i}.npz", allow_pickle=False) as f:
            return f["x"]
    import h5py

    with h5py.File(folder / "fields.h5", "r") as f:
        return f["x"][...] if i is None else f["x"][i]


def _time(fn):
    start = perf_counter()
    cpu = process_time()
    fn()
    return perf_counter() - start, process_time() - cpu


def _memory(fn):
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def benchmark(x, root, repeats=3, reserve=RESERVE, formats=FORMATS):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    check(
        x.ndim == 2
        and x.dtype == np.float64
        and 2 <= len(x) <= 32
        and x.nbytes < 64 * 2**20
        and np.isfinite(x).all()
        and 1 <= repeats <= 10,
        "require 2..32 small finite native rows and 1..10 trials",
    )
    check(
        shutil.disk_usage(root).free >= reserve + 2 * x.nbytes + 2**20,
        "insufficient disk for temporary copy",
    )
    results = {}
    order = np.random.default_rng(2026).permutation(len(x))[:5]
    for kind in formats:
        version = np.__version__
        if kind.startswith("hdf5"):
            try:
                import h5py
            except ImportError:
                results[kind] = dict(status="NOT_INSTALLED")
                continue
            version = h5py.__version__
        if kind == "zarr":
            try:
                import zarr
            except ImportError:
                results[kind] = dict(status="NOT_INSTALLED")
                continue
            version = zarr.__version__
            if not version.startswith("3."):
                results[kind] = dict(status="UNSUPPORTED_VERSION", library=version)
                continue
        trials = []
        for _ in range(repeats):
            with TemporaryDirectory(dir=root) as tmp:
                folder = Path(tmp)
                write, cpu_write = _time(lambda: _write(folder, kind, x))
                size = sum(p.stat().st_size for p in _files(folder))

                # Force access to every coefficient. Sequential NPZ decodes only once.
                def sequential():
                    if kind in ("frame_npz", "chunk4"):
                        return sum(
                            float(_read(folder, kind, i).sum()) for i in range(len(x))
                        )
                    return float(_read(folder, kind).sum())

                def random():
                    return sum(float(_read(folder, kind, int(i)).sum()) for i in order)

                seq, cpu_seq = _time(sequential)
                access, cpu_access = _time(random)
                peak_seq = _memory(sequential)
                peak_random = _memory(random)
                if kind in ("chunk4", "frame_npz"):
                    rows = (_read(folder, kind, i) for i in range(len(x)))
                else:
                    rows = iter(_read(folder, kind))
                check(
                    all(
                        a.dtype == np.float64 and a.tobytes() == b.tobytes()
                        for a, b in zip(rows, x, strict=True)
                    ),
                    "lossy storage " + kind,
                )
                check(
                    all(
                        _read(folder, kind, int(i)).tobytes() == x[i].tobytes()
                        for i in order
                    ),
                    "random row mismatch",
                )
                # Corrupt only the temporary product and test file-level quarantine.
                file = (
                    folder / "c" / "0" / "0" if kind == "zarr" else min(_files(folder))
                )
                checksum = sha(file)
                with file.open("r+b") as stream:
                    stream.truncate(file.stat().st_size // 2)
                check(sha(file) != checksum, "torn file not detected")
                lost = (
                    1
                    if kind in ("frame_npz", "zarr")
                    else min(4, len(x))
                    if kind == "chunk4"
                    else len(x)
                )
                if lost < len(x):
                    check(
                        _read(folder, kind, len(x) - 1).tobytes() == x[-1].tobytes(),
                        "unrelated row affected",
                    )
                trials.append(
                    dict(
                        write_s=write,
                        read_all_s=seq,
                        random_row_s=access / len(order),
                        cpu_write_s=cpu_write,
                        cpu_read_s=cpu_seq,
                        cpu_random_row_s=cpu_access / len(order),
                        peak_read_traced_bytes=peak_seq,
                        peak_random_traced_bytes=peak_random,
                    )
                )
        med = {k: float(np.median([v[k] for v in trials])) for k in trials[0]}
        results[kind] = dict(
            status="PASS",
            library=version,
            bytes=size,
            raw_over_stored=x.nbytes / size,
            max_abs_error=0.0,
            truncation_detected=True,
            rows_quarantined=lost,
            median=med,
            trials=trials,
        )
    return dict(
        shape=list(x.shape),
        raw_bytes=x.nbytes,
        random_indices=order.tolist(),
        results=results,
    )


def projection(
    frames=200,
    current_mb=1.0,
    history_mb=0.85,
    overhead_mb=8.0,
    stride=32,
    seconds_per_step=0.56,
):
    """Planning sensitivity. Current arrays uncompressed, per-layout allowance includes graph."""
    check(
        type(frames) is int
        and frames > 0
        and type(stride) is int
        and stride > 0
        and all(
            type(v) in (int, float) and 0 < v < np.inf
            for v in [current_mb, history_mb, overhead_mb, seconds_per_step]
        ),
        "invalid projection assumptions",
    )
    result = {}
    for every in (1, 5, 10):
        gb = (
            current_mb * frames
            + history_mb * ((frames + every - 1) // every)
            + overhead_mb
        ) / 1000
        costs = {}
        for n in (60, 480):
            # Include alternate layouts, time controls, failed jobs, finer variants, anchors.
            ledger = dict(
                primary=n,
                alternate_layout=int(np.ceil(0.2 * n)),
                time_controls=int(np.ceil(0.1 * n)),
                failed=int(np.ceil(0.1 * n)),
                fourfold_resolution=4 * int(np.ceil(0.1 * n)),
                anchors=4,
            )
            single = gb * sum(ledger.values())
            scratch = gb * (2 * 4 + 1)
            costs[str(n)] = dict(
                equivalent_counts=ledger,
                single_GB=single,
                backup_GB=single,
                temporary_GB=scratch,
                total_GB=2 * single + scratch,
            )
        result[str(every)] = dict(
            trajectory_GB=gb,
            worst_replay_steps=every * stride - 1,
            extra_replay_s=(every - 1) * stride * seconds_per_step,
            scenarios=costs,
        )
    return dict(
        inputs=dict(
            frames=frames,
            current_MB=current_mb,
            history_MB=history_mb,
            overhead_MB=overhead_mb,
            steps_per_frame=stride,
            seconds_per_step=seconds_per_step,
        ),
        history_every=result,
    )
