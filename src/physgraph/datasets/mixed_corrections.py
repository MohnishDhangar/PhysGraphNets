"""Sparse current-system dataset contract and physical-case split validation."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from physgraph.datasets.flow_pignn import identity
from physgraph.experiments.flow_n1_m3 import _atomic, _json
from physgraph.io.flow_archive import _load, _save
from physgraph.profiling.flow_linear import file_sha256


def freeze_splits(destination, cases, *, untouched_dfg=True):
    """Bind each physical case, across time and resolution, to exactly one split."""
    split = {}
    for case, assignment, is_dfg in cases:
        if assignment not in ("train","validation","test"):
            raise ValueError("invalid split assignment")
        if untouched_dfg and is_dfg and assignment!="test":
            raise ValueError("the published DFG case is reserved across all resolutions")
        if case in split and split[case]!=assignment:
            raise ValueError("one physical case was assigned to multiple splits")
        split[case] = assignment
    if not {"train","validation"} <= set(split.values()):
        raise ValueError("training and validation require separate physical cases")
    if destination.exists():
        raise ValueError("split contract is immutable once frozen")
    record = dict(schema=1,assignments=split,untouched_dfg=untouched_dfg,normalization_source="train")
    _atomic(destination,record|{"sha256":identity(record)})
    return record


def write_system(path, system, case, target, split_path):
    physical_id = identity(asdict(case))
    split = _checked_split(split_path)
    assignment = split["assignments"][physical_id]
    rhs = system.right_hand_side
    indptr, indices, values = system.matrix.getValuesCSR()
    shape = system.matrix.getSize()
    matrix = csr_matrix((values,indices,indptr),shape=shape)
    _verify_target(matrix,rhs,target,system.fixed)
    _save(path, indptr=indptr, indices=indices, values=values, shape=shape,
          rhs=rhs, trial=system.trial, fixed=system.fixed, target=target,
          time=system.time, step=system.step, dt=system.identity.dt,
          mesh=system.identity.mesh_sha256, layout=system.identity.layout_sha256,
          datum=system.identity.pressure_datum, physical_id=physical_id,
          split=assignment, split_sha256=split["sha256"])
    return dict(path=Path(path).name, sha256=file_sha256(path), physical_id=physical_id,
                split=assignment, time=system.time, mesh_sha256=system.identity.mesh_sha256,
                layout_sha256=system.identity.layout_sha256)


def _checked_split(path):
    split = _json(path)
    if split["sha256"]!=identity({k:v for k,v in split.items() if k!="sha256"}):
        raise ValueError("split contract checksum mismatch")
    return split


def _verify_target(matrix,rhs,target,fixed):
    if (target.shape!=rhs.shape or target.dtype!=np.float64 or not np.isfinite(target).all()
            or np.any(target[fixed]) or not np.isfinite(rhs).all()
            or np.linalg.norm(matrix@target-rhs)>1.1e-14+2e-10*np.linalg.norm(rhs)):
        raise ValueError("independent target fails the current correction residual or trace")


def read_system(path, checksum, split_path):
    if file_sha256(path)!=checksum:
        raise ValueError("sparse current-system artifact checksum mismatch")
    result = _load(path)
    split = _checked_split(split_path)
    if (result["split_sha256"]!=split["sha256"]
            or split["assignments"][str(result["physical_id"])]!=str(result["split"])
            or result["datum"]!="natural" or result["time"]!=result["dt"]*result["step"]):
        raise ValueError("sparse current-system split, pressure or timestamp mismatch")
    matrix = csr_matrix((result["values"],result["indices"],result["indptr"]),shape=tuple(result["shape"]))
    _verify_target(matrix,result["rhs"],result["target"],result["fixed"])
    return result
