"""Optional process CPU time accounting alongside nonoverlapping solver phases."""
from time import perf_counter, process_time


class ThreadTime:
    def __init__(self):
        self.rows = {}

    def watch(self, name, function):
        row = self.rows.setdefault(name,dict(calls=0,cpu_s=0.,wall_s=0.))

        def measured(*args, **kwargs):
            cpu, wall = process_time(), perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                row['cpu_s'] += process_time()-cpu
                row['wall_s'] += perf_counter()-wall
                row['calls'] += 1

        return measured

    def install(self, solver):
        solver.assemble_matrix = self.watch('matrix_assembly',solver.assemble_matrix)
        solver._read_residual = self.watch('nonlinear_residual',solver._read_residual)
        solver.ksp = MeasuredKSP(solver.ksp,self)


class MeasuredKSP:
    def __init__(self,ksp,observer):
        self.original = ksp
        self.setUp = observer.watch('ksp_setup_including_factor',ksp.setUp)
        self.solve = observer.watch('ksp_solve',ksp.solve)

    def __getattr__(self,name):
        return getattr(self.original,name)
