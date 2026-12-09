# Stage 3C CPU replay and GPU handoff

**Decision.** Retain the existing CPU solver and admit one block candidate to bounded GPU component testing. The CPU experiment establishes numerical parity on the selected inputs. GPU parity, cost, timestep integration and autonomous promotion remain open.

## Evidence and implementation

The feature branch starts at the Stage 3B numerical revision `cf4f582403aac741dc84fadefadf93b957a28fb6`. It descends from public main through the released numerical Git bundles. The release tag alone points at main. The replay implementation is `6ffbab129df0fee36015c88653e7324266bc0b10`. The verified Stage 3A manifest identifies dirty producer `fdf0d8476456e5340a71d7c0fef02a5ddf568273` and source digest `2bd926a38f4e74b185076a1815c861b20876ad009a63bce21e57eb9eda88f772`. The Stage 3B scorer is the branch base. Both outer archive digests, the selected fixture/history digests and the verification of all 2,168 evidence records are in the intake receipt. The results ZIP includes commands, hardware, package identities, thresholds in the identified source, scientific metrics and failed/blocked stage receipts. [CPU results](Stage3C_CPU_Results.zip)

## Mixed-system measurements

Both canonical reduced maps reproduce all 57,410 free velocity and 7,651 pressure indices. Both pressure blocks are zero. The Frobenius ratio of the antisymmetric difference to the matrix norm is 0.00000487 at startup and 0.467 in the wake. The original residual gate is absolute residual ≤ 1.1e-14 + 2e-10 times RHS norm. Maximum coefficient difference must also be ≤ 1e-9. The runner reports separate block and FE-norm discrepancies. A zero RHS has a defined absolute check and a null relative statistic.

The candidate uses right-preconditioned restarted GMRES with a fixed upper triangular block approximation. For blocks F, G and B, the pressure operator approximates the negative Schur complement by −B diag(F)⁻¹ G. This retains the actual time derivative, viscosity and convection diagonal from each operator. It introduces no auxiliary pressure boundary or gauge. SuperLU factors the small positive-sign pressure approximation and the apply restores the minus sign. Three Jacobi updates approximate the inverse velocity block. Each case starts with independently prepared factors.

| Level-16 Newton fixture | Stored RHS-relative residual | Candidate RHS-relative residual | Maximum coefficient difference | Candidate setup / first solve (s) | MUMPS setup / first solve (s) |
|---|---:|---:|---:|---:|---:|
| Step 1 | 1.75e-12 | 3.64e-13 | 1.14e-13 | 0.095 / 0.839 | 0.894 / 0.021 |
| Step 1201 | 1.22e-15 | 8.92e-14 | 2.15e-13 | 0.095 / 1.050 | 0.832 / 0.019 |

Both candidates used 96 Arnoldi iterations. The accepted maximum velocity and pressure FE difference norms across both were 4.03e-15 and 7.30e-14. Repeated fixed-matrix solves took 0.833 and 1.117 s for the candidate. The CPU direct controls passed. The candidate reduced setup cost but a factored MUMPS solve was much faster per RHS. This is a component timing on one executor, one process per track, one BLAS thread, PETSc 3.25.6 and real FP64. The experiment measured two genuine operators with different sparsity and a repeated RHS per operator. It supplies no measured refresh policy for a sequence of evolving Newton matrices.

## Consistent-mass physical projection

The KKT target preserves the prescribed trace, the open outlet and the consistent P2 mass. A persistent direct CPU factor supplies the reference for the same four Level-16 RHS. The two retained native fields end at 0.12 and 6.12 s. The divergent control perturbs only the free velocity and retains the nonzero wake boundary. The fourth input perturbs an already projected wake field at near-roundoff scale. All four traverse the solver. Pressure probes use the retained pressure, which projection preserves.

| Input | Direct solve (s) | Candidate application (s) | Maximum field difference | Weighted continuity after projection |
|---|---:|---:|---:|---:|
| Startup | 0.046 | 0.197 | 0 | 5.24e-16 |
| Wake | 0.052 | 0.195 | 0 | 7.95e-15 |
| Divergent control | 0.044 | 0.181 | 8.69e-13 | 3.85e-12 |
| Near-feasible control | 0.044 | 0.186 | 0 | 7.94e-15 |

All trace changes were exactly zero. The divergent control required a correction of 0.00497 in the velocity mass norm. Its direct/candidate difference in that norm was 2.39e-14. The persistent direct setup took 3.623 s and the candidate setup 0.090 s. At these mean per-RHS costs an illustrative crossover is about 25 RHS per fixed operator. This extrapolation excludes common geometry work, assumes the four-case mix, and needs replication before use as a production policy. Direct CPU projection remains the baseline for a long trajectory.

## GPU experiment and promotion

This executor exposed two CPU-equivalents and 8 GiB cgroup RAM. PETSc has CPU MUMPS and lacks CUDA and HIP. GPU tasks recorded blocked receipts. The notebook tests a CUDA 12 CuPy/SciPy hybrid. Its pressure factorization and small restarted least-squares solve execute on the host. CSR actions, Krylov-vector algebra and triangular solves target the device. It records synchronized upload, setup, application, readback, per-case scoring, memory and cold-context diagnostics. CPU-side assembly, interface conversions, and host-device movement contribute to the costs. The value-only copy measurement is an isolated diagnostic. This experiment does not establish a device-resident DOLFINx or NGSolve backend.

**C4 and C5 decision: DEFER.** No GPU permit-to-promote measurement exists. In the prior NACA histories, eliminating only the timed linear solve yields an ideal advance-speed ceiling of roughly 1.44–1.52×. Recompute that bound for each target. For the actual allocated machine, compare against its fastest qualified CPU control, distinguish single-request latency from batch throughput, and alternate three process-level pairs for a promising candidate. Require at least 1.25× complete-request speedup or a predeclared enabling capacity benefit. Count setup, assembly, synchronization, output, scoring and recovery. Verify physical operator parity before progressing through startup/wake windows, a complete matched from-rest Level-16 pair, and replication.

## Scientific scope carried forward

Level-32 N1 versus Nstar relative differences were 0.00501% in velocity and 0.00393% in pressure. Timestep-halving lift RMS was 4.10% across shared times and 5.46% at 6–8 s. The finer fixed-polygon pair still differed by 9.45% in lift and 10.45% in pressure difference. Thus a faithful backend can reproduce a solution whose instantaneous forces remain mesh- or timestep-sensitive. Both NACA trajectories reached 40 s with unresolved stationarity. The available NGSolve agreement covers steps 525–532. The measured Level-8 CPU batch median was 27.68 scored trajectories/hour for two one-thread workers versus 14.21 for one single-thread worker. None of these experiments needs repeating for GPU fixture replay. PIGNN, OpenFOAM and SU2 remain frozen.
