# Stage 3C decision record • 10 December 2026

**Decision: close the backend selection investigation and use the qualified CPU solver for Stage 3B.** The final Kaggle Tesla T4 run passed all six component checks. The tested hybrid CUDA implementation supplied no measured performance reason to integrate it into the trajectory solver. Whole-timestep GPU integration and autonomous GPU validation are deferred.

| Level-16 mixed operator | CPU first scored request | CUDA first scored request | CPU reused | CUDA reused |
|---|---:|---:|---:|---:|
| Startup, step 1 | 1.33 s | 12.96 s | 1.16 s | 8.29 s |
| Wake, step 1201 | 1.63 s | 8.49 s | 1.42 s | 8.29 s |

The paired projection receipts cover the same four fields on each backend. Both passed the physical checks. Preserve the CPU direct projection as the acceptance control. These are frozen component timings on one allocation. They establish neither a CPU/GPU crossover for larger cases nor an autonomous CFD speed ratio. The earlier allocation that lacked libcublas produced blocked CUDA receipts and is a separate environment record.

The numerical evidence is in the handoff ZIP under stage3c/PhysGraphNets_Stage3C_Results.zip. The CPU replay assessment specifies the actual mixed operator, consistent-mass projection, constraints and thresholds. This decision concerns execution backend only. Stage 3B retains separate cylinder and NACA decisions, and the PIGNN freeze continues.
