"""Disk-backed native fields and bounded reference access for cold M3 runs."""
from pathlib import Path

import numpy as np

from physgraph.profiling.flow_linear import iter_array_frames


class NativeFrameSpool:
    """Fixed-width native payload. Only the request manifest publishes a complete run."""

    def __init__(self, path, velocity_shape, pressure_shape, *, create=True):
        self.paths = {key: Path(path)/f"{key}.raw" for key in ("velocity", "pressure")}
        self.shapes = dict(velocity=velocity_shape, pressure=pressure_shape)
        self.frame_sizes = {name: int(np.prod(shape))*8 for name, shape in self.shapes.items()}
        if create:
            Path(path).mkdir()
            for filename in self.paths.values():
                filename.touch(exist_ok=False)

    def append(self, u, p):
        for name, field in (("velocity", u), ("pressure", p)):
            if field.shape != self.shapes[name] or field.dtype != np.float64:
                raise ValueError("invalid candidate native field in scoring spool")
            with self.paths[name].open("ab") as stream:
                field.tofile(stream)

    def frames(self, ids):
        with self.paths["velocity"].open("rb") as u, self.paths["pressure"].open("rb") as p:
            for name, stream in (("velocity", u), ("pressure", p)):
                if self.paths[name].stat().st_size != len(ids)*self.frame_sizes[name]:
                    raise ValueError("incomplete or oversized scoring spool")
            for index in ids:
                pair = [np.fromfile(stream, dtype=np.float64, count=self.frame_sizes[key]//8)
                        .reshape(self.shapes[key]) for key, stream in (("velocity", u), ("pressure", p))]
                yield index, *pair

    @property
    def size_bytes(self):
        return sum(path.stat().st_size for path in self.paths.values())


def reference_frames(path, ids):
    """Walk each compressed member once, monotonically, using native pressure indexing."""
    ids = list(ids)
    if ids != sorted(set(ids)) or any(i <= 0 for i in ids):
        raise ValueError("reference scoring requires increasing solved physical indices")
    velocities = iter_array_frames(path, "velocity", ids)
    pressures = iter_array_frames(path, "pressure", [i-1 for i in ids])
    for (i, u), (j, p) in zip(velocities, pressures, strict=True):
        if i != j+1:
            raise ValueError("reference velocity and pressure timestamps differ")
        yield i, u, p
