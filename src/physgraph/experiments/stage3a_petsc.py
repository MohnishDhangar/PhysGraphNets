"""Probe explicit PETSc device types on the two sealed DFG Newton systems."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz

from physgraph.io.manifest import write_manifest
from physgraph.profiling.flow_linear import file_sha256


def check(fixtures, output, *, backend, repeats):
    from petsc4py import get_config
    from petsc4py import PETSc

    packages = {'hip': 'hip', 'cuda': 'cuda', 'kokkos': 'kokkos'}
    matrix_types = {'cpu': 'aij', 'hip': 'aijhipsparse', 'cuda': 'aijcusparse', 'kokkos': 'aijkokkos'}
    wanted = matrix_types[backend]
    config = dict(backend=backend, petsc=PETSc.Sys.getVersion(), petsc_arch=get_config().get('PETSC_ARCH'),
                  matrix=wanted, repetitions=repeats, scalar=str(np.dtype(PETSc.ScalarType)),
                  fixture_manifest_sha256=file_sha256(fixtures/'manifest.json'))
    begun = perf_counter()
    report = dict(status='running', cases=[])
    output.mkdir(parents=True)

    def save():
        write_manifest(output/'manifest.json',config,report,perf_counter()-begun)

    if backend in packages and not PETSc.Sys.hasExternalPackage(packages[backend]):
        report.update(status='unsupported', reason=f'PETSc lacks {backend}')
        save()
        return False
    if np.dtype(PETSc.ScalarType) != np.float64:
        raise ValueError('DFG fixtures require real float64 PETSc')

    inventory = json.loads((fixtures/'manifest.json').read_text())['metrics']['cases']
    for case in inventory:
        where = fixtures/case['path']
        row = dict(fixture=case['path'], status='running', shape=case['shape'], nnz=case['nnz'])
        try:
            for name in ('matrix','vectors'):
                if file_sha256(where/(name+'.npz')) != case[name+'_sha256']:
                    raise ValueError('mixed fixture checksum mismatch')
            matrix = load_npz(where/'matrix.npz').tocsr()
            with np.load(where/'vectors.npz',allow_pickle=False) as inputs:
                rhs, expected = inputs['rhs'], inputs['reference']
            row.update(run_case(PETSc,matrix,rhs,expected,wanted,repeats))
        except (PETSc.Error, RuntimeError, ValueError) as error:
            row.update(status='failed', reason=f'{type(error).__name__}: {error}')
        report['cases'].append(row)
        save()
    report['status'] = 'passed' if all(row['status']=='passed' for row in report['cases']) else 'failed'
    save()
    return report['status']=='passed'


def run_case(petsc, csr, rhs, expected, wanted, repeats):
    """Use collective completion for solves and a norm barrier for resident SpMV."""
    initial = perf_counter()
    operator = petsc.Mat().createAIJ(size=csr.shape, csr=(
        csr.indptr.astype(petsc.IntType), csr.indices.astype(petsc.IntType), csr.data), comm=petsc.COMM_SELF)
    operator.assemble()
    if wanted != 'aij':
        operator.convert(wanted)
    device = operator
    x, y = device.createVecs()
    ksp = petsc.KSP().create(petsc.COMM_SELF)
    try:
        if wanted != 'aij' and wanted not in device.getType():
            raise RuntimeError('PETSc selected a different matrix backend')
        x.setArray(expected.copy())
        device.mult(x,y)
        got = y.getArray(readonly=True).copy()
        matrix_transfer_cold_s = perf_counter()-initial
        target = csr@expected
        mv_error = float(np.linalg.norm(got-target)/max(np.linalg.norm(target),1.))
        measurements = []
        for _ in range(repeats):
            tick = perf_counter()
            device.mult(x,y)
            y.norm()
            measurements.append(perf_counter()-tick)
        ksp.setOperators(device)
        if wanted == 'aij':
            ksp.setType('preonly')
            ksp.getPC().setType('lu')
            ksp.getPC().setFactorSolverType('mumps')
        else:
            # A capability control exposes convergence and residency separately from a future PC.
            ksp.setType('gmres')
            ksp.getPC().setType('none')
        ksp.setTolerances(rtol=1e-11,atol=1e-13,max_it=120)
        ksp.setFromOptions()
        tick = perf_counter()
        ksp.setUp()
        setup_s = perf_counter()-tick
        tick = perf_counter()
        y.setArray(rhs.copy())
        ksp.solve(y,x)
        answer = x.getArray(readonly=True).copy()
        solve_s = perf_counter()-tick
        residual = float(np.linalg.norm(csr@answer-rhs)/max(np.linalg.norm(rhs),1.))
        discrepancy = float(np.max(np.abs(answer-expected)))
        reason = int(ksp.getConvergedReason())
        passed = (bool(np.isfinite(answer).all()) and reason>0 and mv_error<=1e-12
                  and residual<=1e-10 and discrepancy<=1e-9)
        return dict(status='passed' if passed else 'failed_numerical_check',
                    mat_type=device.getType(), vec_type=x.getType(), ksp=ksp.getType(),
                    pc=ksp.getPC().getType(), iterations=ksp.getIterationNumber(),
                    convergence_reason=reason, spmv_error=mv_error,
                    cold_operator_upload_apply_download_s=matrix_transfer_cold_s,
                    spmv_plus_norm_sync_s=measurements, pc_setup_s=setup_s,
                    solve_including_vector_transfers_s=solve_s, scaled_true_residual=residual,
                    max_coefficient_error=discrepancy)
    finally:
        ksp.destroy()
        x.destroy()
        y.destroy()
        operator.destroy()
