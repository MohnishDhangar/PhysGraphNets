"""Pinned archive intake and canonical reduced Taylor–Hood indexing."""
import hashlib
import json
import zipfile

import numpy as np
from scipy.sparse import load_npz

from physgraph.profiling.flow_linear import file_sha256
from physgraph.experiments.stage1_dfg import geometry
from physgraph.fem.stokes_boundary import stokes_partition

A_SHA = "5d7e63764bf4874fca839be160b62203b9cd56d483fbbb37587709033979b991"
B_SHA = "5c9bdd515f90448aaf9a326cce73199645c4d23f6116d9fe77176edc2844ff24"
CASES = ("step00001", "step01201")
HISTORIES = ("cpu-t1-startup24-screen", "cpu-t1-wake24-screen")


def intake(a, b, cache):
    for path, expected in ((a, A_SHA), (b, B_SHA)):
        if file_sha256(path) != expected:
            raise ValueError(f"archive digest mismatch: {path}")
    cache.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(a) as z:
        inventory = json.loads(z.read("fixtures/manifest.json"))
        cases = {r["path"]: r for r in inventory["metrics"]["cases"]}
        selected = ["fixtures/manifest.json"]
        for case in CASES:
            for key in ("matrix", "vectors"):
                name = f"fixtures/{case}/{key}.npz"
                if hashlib.sha256(z.read(name)).hexdigest() != cases[case][key+"_sha256"]:
                    raise ValueError(name)
                selected.append(name)
        selected += [f"raw/{case}/request/fields_history.npz" for case in HISTORIES]
        hashes = {}
        for name in selected:
            target = cache / name
            target.parent.mkdir(parents=True, exist_ok=True)
            data = z.read(name)
            target.write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
    with zipfile.ZipFile(b) as z:
        manifest = json.loads(z.read("MANIFEST.json"))
        entries = manifest["files"]
        if len(set(z.namelist())) != len(entries)+1 or len(z.namelist()) != len(entries)+1:
            raise ValueError("archive/manifest membership mismatch")
        if set(z.namelist()) != {"MANIFEST.json", *(r["file"] for r in entries)}:
            raise ValueError("unlisted archive members")
        revisions = set()
        for r in entries:
            data = z.read(r["file"])
            if len(data) != r["bytes"] or hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise ValueError(r["file"])
            if r["file"].endswith("_COMPARISON_SUMMARY.json"):
                revisions.add(json.loads(data)["source_revision"])
    return dict(stage3a=A_SHA, stage3b=B_SHA, files=hashes, verified_records=len(entries),
                producer=inventory["code_revision"], dirty=inventory["git_dirty"],
                producer_hash=inventory["source_sha256"], scorers=sorted(revisions))


def checked_split(free, prescribed, nv, npres):
    full = np.arange(2*nv+npres)
    expected = np.setdiff1d(full, np.r_[prescribed, prescribed+nv])
    if free.dtype.kind not in "iu" or not np.array_equal(free, expected):
        raise ValueError("free map differs from canonical component-major map")
    return np.count_nonzero(free < 2*nv)


def fixture(cache, case, grid):
    folder = cache / "fixtures" / case
    a = load_npz(folder/"matrix.npz").tocsr()
    with np.load(folder/"vectors.npz", allow_pickle=False) as d:
        b, x, free = d["rhs"], d["reference"], d["free"]
    prescribed = stokes_partition(grid.space, grid.case.dirichlet_tags, grid.case.tractions)[0]
    nv, npres = len(grid.space.points), len(grid.mesh.nodes)
    split = checked_split(free, prescribed, nv, npres)
    if a.shape != (65061, 65061) or split != 57410 or b.shape != x.shape or x.shape != (65061,):
        raise ValueError("unexpected mixed system dimensions")
    if any(v.dtype != np.float64 or not np.isfinite(v).all() for v in (a.data,b,x)):
        raise ValueError("expected finite real FP64 system")
    if np.any(a[split:, split:].data):
        raise ValueError("pressure block is nonzero")
    return a,b,x,free,split


def grid16():
    return geometry(dict(level=16, dt=.005, last=1600))
