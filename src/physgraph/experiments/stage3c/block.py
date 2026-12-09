"""Right block-triangular preconditioning of the original mixed operator."""
from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sl

# CoupledOseen accepts ||r|| <= 1.1e-14 + 2e-10 ||b||.
# Additional frozen correction parity follows stage3a_petsc.run_case.
def residual(a, b, x, split):
    r = b - a @ x
    norm, rhs = float(np.linalg.norm(r)), float(np.linalg.norm(b))
    return dict(absolute=norm, rhs_norm=rhs, relative=norm/rhs if rhs else None,
                velocity=float(np.linalg.norm(r[:split])), pressure=float(np.linalg.norm(r[split:])),
                accepted=bool(np.isfinite(norm) and norm <= 1.1e-14 + 2e-10*rhs))


class Backend:
    def __init__(self, gpu):
        self.gpu = gpu
        if gpu:
            import cupy
            from cupyx.scipy import sparse as device_sparse
            from cupyx.scipy.sparse import linalg as device_linalg
            self.xp, self.sp, self.la = cupy, device_sparse, device_linalg
        else:
            self.xp, self.sp, self.la = np, sparse, sl

    def barrier(self):
        if self.gpu:
            self.xp.cuda.get_current_stream().synchronize()

    def host(self, x):
        return x.get() if self.gpu else x

    def now(self):
        self.barrier()
        return perf_counter()


class BlockSolve:
    """Fixed upper triangular inverse; Jacobi-polynomial F inverse and SIMPLE Schur."""
    def __init__(self, a, split, backend):
        self.backend, self.split = backend, split
        t = backend.now()
        f, g, b = a[:split,:split], a[:split,split:], a[split:,:split]
        diagonal = f.diagonal()
        if np.any(diagonal <= 0):
            raise ValueError("nonpositive velocity diagonal")
        # The Schur complement is -B F^-1 G. diag(F) retains the BE/BDF2
        # alpha/dt mass term, diffusion and Newton diagonal on the real free map.
        schur = (b.multiply(1/diagonal) @ g).tocsc()
        host = backend.now()
        self.a = backend.sp.csr_matrix(a)
        operator_ready = backend.now()
        self.f, self.g = [backend.sp.csr_matrix(q) for q in (f,g)]
        self.di = backend.xp.asarray(1/diagonal)
        sp = backend.sp.csc_matrix(schur)
        upload = backend.now()
        # CuPy splu performs SuperLU factorization on CPU; triangular applies
        # use device factors. Account for adapter transfers and setup here.
        self.factor = backend.la.splu(sp)
        end = backend.now()
        self.setup = dict(host_blocks_s=host-t, operator_structure_and_values_s=operator_ready-host,
                          preconditioner_upload_s=upload-operator_ready,
                          factor_setup_s=end-upload, total_s=end-t)

    def apply(self, y):
        p = -self.factor.solve(y[self.split:])
        h = y[:self.split] - self.g @ p
        u = self.di*h
        for _ in range(2):
            u += .65*self.di*(h-self.f@u)
        return self.backend.xp.concatenate((u,p))

    def solve(self, b):
        dev = self.backend
        start = dev.now()
        rhs = dev.xp.asarray(b)
        uploaded = dev.now()
        apps = 0
        def action(y):
            nonlocal apps
            apps += 1
            return self.a @ self.apply(y)
        op = dev.la.LinearOperator(self.a.shape, matvec=action, dtype=np.float64)
        x = dev.xp.zeros_like(rhs)
        cycles = 0
        iterations = 0
        def counted(_):
            nonlocal iterations
            iterations += 1
        # Solve normalized residual equations, including near-roundoff RHS.
        # Each library gets one 32-vector restart per outer cycle.
        for cycle in range(8):
            r = rhs-self.a@x
            rn = float(dev.xp.linalg.norm(r))
            if rn == 0 or (cycle and rn <= 2e-12*np.linalg.norm(b)):
                break
            opts = dict(restart=32, maxiter=32 if dev.gpu else 1, atol=0.)
            opts["tol" if dev.gpu else "rtol"] = 2e-12
            if not dev.gpu:
                opts.update(callback=counted, callback_type="pr_norm")
            y, info = dev.la.gmres(op, r/rn, **opts)
            if info < 0:
                raise RuntimeError(f"Krylov breakdown {info}")
            x += rn*self.apply(y)
            cycles += 1
            if dev.gpu:
                # CuPy 13.6 performs a complete Arnoldi restart before checking tolerance.
                iterations += min(32, len(b))
        solved = dev.now()
        answer = dev.host(x)
        end = dev.now()
        return answer, dict(rhs_upload_s=uploaded-start, krylov_s=solved-uploaded,
                            readback_s=end-solved, total_s=end-start, restart_cycles=cycles, iterations=iterations,
                            krylov_operator_applications=apps)
