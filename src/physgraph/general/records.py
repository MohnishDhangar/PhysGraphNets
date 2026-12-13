"""Immutable, externally pinned bundles. One writer per destination on a POSIX filesystem."""

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from physgraph.experiments.stage3b.seals import sync_directory

from .geometry import check, digest, encode


def sha(path):
    result = hashlib.sha256()
    with open(path, "rb") as src:
        for buf in iter(lambda: src.read(1024 * 1024), b""):
            result.update(buf)
    return result.hexdigest()


def key(value):
    check(
        isinstance(value, str)
        and len(value) == 64
        and set(value) <= set("abcdef0123456789"),
        "require lowercase SHA-256",
    )
    return value


def write_json(path, data):
    with path.open("xb") as stream:
        stream.write(encode(data) + b"\n")


@contextmanager
def stage(path, estimate, reserve):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    check(
        not path.exists() and not path.is_symlink(),
        "immutable destination already exists",
    )
    check(
        reserve >= 0
        and shutil.disk_usage(path.parent).free >= reserve + estimate + 2**20,
        "insufficient disk capacity for export and reserve",
    )
    with TemporaryDirectory(dir=path.parent, prefix=".staging-") as tmp:
        block = Path(tmp) / "contents"
        block.mkdir()
        yield block
        for f in block.iterdir():
            with f.open("rb") as stream:
                os.fsync(stream.fileno())
        sync_directory(block)
        check(
            not path.exists() and shutil.disk_usage(path.parent).free >= reserve,
            "destination conflict or reserve breached",
        )
        block.rename(path)
        sync_directory(path.parent)


def seal(path, metadata):
    files = {
        f.name: dict(bytes=f.stat().st_size, sha256=sha(f)) for f in path.iterdir()
    }
    manifest = metadata | dict(files=files)
    write_json(path / "manifest.json", manifest)
    return digest(manifest)


def inspect(path, pin, schema, files):
    path = Path(path)
    check(not path.is_symlink() and path.is_dir(), "missing or invalid bundle")
    check(
        {f.name for f in path.iterdir()} == set(files) | {"manifest.json"}
        and all(f.is_file() and not f.is_symlink() for f in path.iterdir()),
        "incomplete or ambiguous bundle",
    )
    data = json.loads((path / "manifest.json").read_bytes())
    check(
        digest(data) == key(pin)
        and data.get("schema") == schema
        and set(data.get("files", {})) == set(files),
        "bundle identity, schema or members mismatch",
    )
    for name in files:
        f = path / name
        check(
            data["files"][name] == dict(bytes=f.stat().st_size, sha256=sha(f)),
            "corrupt " + name,
        )
    return data


def array(path, shape, dtype):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    check(
        a.shape == shape
        and a.dtype == np.dtype(dtype)
        and a.flags.c_contiguous
        and path.stat().st_size == a.offset + a.nbytes,
        "unexpected dimensions, precision, ordering or trailing data",
    )
    return a
