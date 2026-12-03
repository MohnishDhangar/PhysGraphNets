"""Independent full-Newton DFG worker using NGSolve's natural pressure sign."""
import json
import os
from time import perf_counter

import numpy as np

from physgraph.experiments.flow_cold_frames import reference_frames
from physgraph.experiments.flow_reference import mesh_fingerprint
from physgraph.experiments.stage1_dfg import _metadata, _spool, geometry, write_json
from physgraph.io.flow_archive import _save
from physgraph.profiling.flow_linear import file_sha256


def _mesh(grid):
    from netgen.meshing import Element1D, Element2D, FaceDescriptor, Mesh, MeshPoint, Pnt
    from ngsolve import Mesh as FEMMesh

    source = grid.mesh
    netmesh = Mesh(dim=2)
    points = [netmesh.Add(MeshPoint(Pnt(float(x), float(y), 0.))) for x, y in source.nodes]
    netmesh.SetMaterial(1, 'fluid')
    for triangle in source.triangles:
        netmesh.Add(Element2D(1, [points[int(i)] for i in triangle]))
    names = sorted(set(source.boundary_edge_tags))
    for index, tag in enumerate(names, 1):
        netmesh.Add(FaceDescriptor(surfnr=index, domin=1, bc=index))
        netmesh.SetBCName(index-1, tag)
    for (a, b), tag in zip(source.boundary_edges, source.boundary_edge_tags, strict=True):
        netmesh.Add(Element1D([points[a], points[b]], index=names.index(tag)+1))
    netmesh.Compress()
    mesh = FEMMesh(netmesh)
    if mesh.ne != len(source.triangles) or tuple(mesh.GetBoundaries()) != tuple(names):
        raise ValueError('unexpected exact-mesh import')
    return mesh


def _native(mesh, state, grid):
    velocity, pressure = state.components
    u = np.asarray([tuple(velocity(mesh(float(x), float(y)))) for x, y in grid.space.points])
    p = np.asarray([float(pressure(mesh(float(x), float(y)))) for x, y in grid.mesh.nodes])
    return u, p


def _from_native(mesh, state, grid, u, p):
    """Convert nodal P2 values to NGSolve vertex and hierarchical edge coefficients."""
    nodes = len(grid.mesh.nodes)
    scalar = len(grid.space.points)
    velocity, pressure = state.components
    values = velocity.vec.FV().NumPy()
    values[:nodes] = u[:nodes, 0]
    values[scalar:scalar+nodes] = u[:nodes, 1]
    triangles = grid.mesh.triangles
    edges = np.unique(np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    midpoints = grid.mesh.nodes[edges].mean(axis=1)
    if not np.array_equal(grid.space.points[nodes:], midpoints):
        raise ValueError('canonical edge order changed')
    indices = {tuple(pair): i+nodes for i, pair in enumerate(edges)}
    for edge in mesh.edges:
        a, b = sorted(int(vertex.nr) for vertex in edge.vertices)
        dofs = list(velocity.space.GetDofNrs(edge))
        values[dofs] = -8*(u[indices[a, b]]-.5*(u[a]+u[b]))
    pressure.vec.FV().NumPy()[:] = p
    actual = _native(mesh, state, grid)
    errors = [float(np.max(np.abs(a-b))) for a, b in zip(actual, (u,p), strict=True)]
    if max(errors) > 1e-10:
        raise ValueError(f'NGSolve basis or physical-pressure conversion failed {errors}')
    return errors


def _restart(spec, grid, mesh, current, previous, older):
    path = spec['history']
    if file_sha256(path) != spec['history_sha256']:
        raise ValueError('restart input digest mismatch')
    start = spec['start']
    if spec['history_kind'] == 'reference':
        first, second = list(reference_frames(path, [start-1, start]))
        errors_old = _from_native(mesh, current, grid, *first[1:])
        older.vec.data = current.components[0].vec
        errors_now = _from_native(mesh, current, grid, *second[1:])
        previous.vec.data = current.components[0].vec
        return dict(policy='archive_seed_diagnostic', basis_roundtrip_max=[errors_old, errors_now])
    with np.load(path, allow_pickle=False) as saved:
        contract = json.loads(str(saved['contract']))
        if (contract['arm'] != 'full_newton' or contract['completed_step'] != start
                or contract['dt'] != grid.dt or contract['mesh_triangles'] != mesh.ne):
            raise ValueError('incompatible full-Newton checkpoint')
        if spec['history_kind'] == 'historical_ngsolve':
            if (contract['experiment_sha256'] != spec['producer_sha256']
                    or contract['reference_sha256'] != spec['reference_sha256']
                    or len(json.loads(str(saved['rows']))) != start):
                raise ValueError('historical source, archive or row count mismatch')
        elif (contract.get('backend') != spec['backend'] or contract.get('threads') != spec['threads']
              or contract.get('mesh_sha256') != mesh_fingerprint(grid.mesh)
              or contract.get('source_sha256') != file_sha256(__file__)):
            raise ValueError('restart configuration differs')
        for gf, name in ((current, 'state'), (previous, 'previous'), (older, 'older')):
            value, stored = gf.vec.FV().NumPy(), saved[name]
            if value.shape != stored.shape or not np.isfinite(stored).all():
                raise ValueError('invalid NGSolve restart state')
            value[:] = stored
    return dict(policy=spec['history_kind'])


def run(spec, output):
    import ngsolve as ng

    started = perf_counter()
    if spec['threads'] not in (1,2,4,6) or spec['backend'] not in (None,'umfpack','pardiso'):
        raise ValueError('unsupported declared NGSolve thread or inverse selection')
    output.mkdir()
    ng.SetNumThreads(spec['threads'])
    grid = geometry(spec)
    mesh = _mesh(grid)
    velocity = ng.VectorH1(mesh, order=2, dirichlet='left|top|bottom|cylinder')
    pressure = ng.H1(mesh, order=1)
    mixed = ng.FESpace([velocity, pressure])
    if mixed.ndof != 2*len(grid.space.points)+len(grid.mesh.nodes):
        raise ValueError('unexpected mixed FE layout')
    state = ng.GridFunction(mixed)
    previous, older, lagged = (ng.GridFunction(velocity) for _ in range(3))
    history = (_restart(spec, grid, mesh, state, previous, older) if spec['start'] else dict(policy='rest'))
    free = np.asarray(list(mixed.FreeDofs()), dtype=bool)
    integration = ng.dx(bonus_intorder=2)
    u, p = mixed.TrialFunction()
    v, q = mixed.TestFunction()
    residual, delta = state.vec.CreateVector(), state.vec.CreateVector()
    timings = dict(setup_s=perf_counter()-started, rhs_s=0., residual_s=0., assembly_s=0.,
                   factor_s=0., linear_s=0., output_s=0., serialization_s=0.)
    rows = []
    native = _spool(output, grid, 'native')
    indices = list(range(spec['start']+1, spec['last']+1))
    checkpoint_every = spec.get('checkpoint_every', 16)
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError('checkpoint interval must be positive')
    identity = dict(arm='full_newton', dt=grid.dt, mesh_triangles=mesh.ne,
                    backend=spec['backend'], threads=spec['threads'], mesh_sha256=mesh_fingerprint(grid.mesh),
                    source_sha256=file_sha256(__file__), ngsolve_version=ng.__version__)
    task_thread_peak = 0
    with (output/'steps.jsonl').open('x', buffering=1) as progress, ng.TaskManager():
        for step in range(spec['start']+1, spec['last']+1):
            time, dt = step*grid.dt, grid.dt
            alpha = 1. if step == 1 else 1.5
            known = previous if step == 1 else 2*previous-.5*older
            lagged.vec.data = previous.vec if step == 1 else 2*previous.vec-older.vec
            state.components[0].vec.data = lagged.vec
            state.components[0].Set(ng.CoefficientFunction((0., 0.)), definedon=mesh.Boundaries('top|bottom|cylinder'))
            inlet = ng.CoefficientFunction((6*np.sin(np.pi*time/8)*ng.y*(.41-ng.y)/.41**2, 0))
            state.components[0].Set(inlet, definedon=mesh.Boundaries('left'))
            tick = perf_counter()
            b = ng.LinearForm(mixed)
            b += ng.InnerProduct(known/dt, v)*integration
            b.Assemble()
            timings['rhs_s'] += perf_counter()-tick
            form = ng.BilinearForm(mixed)
            form += (alpha/dt*ng.InnerProduct(u,v) + .001*ng.InnerProduct(ng.grad(u),ng.grad(v))
                     + ng.InnerProduct(ng.grad(u)*u,v)-ng.div(v)*p-ng.div(u)*q)*integration

            def residual_norm():
                tick = perf_counter()
                form.Apply(state.vec, residual)
                residual.data -= b.vec
                norm = float(np.linalg.norm(residual.FV().NumPy()[free]))
                timings['residual_s'] += perf_counter()-tick
                return norm

            norm = residual_norm()
            cutoff = 1e-12 + 1e-11*norm
            chosen = spec['backend']
            iterations = 0
            while norm > cutoff and iterations < 10:
                tick = perf_counter()
                form.AssembleLinearization(state.vec)
                timings['assembly_s'] += perf_counter()-tick
                tick = perf_counter()
                factor = form.mat.Inverse(mixed.FreeDofs(), inverse=chosen) if chosen else form.mat.Inverse(mixed.FreeDofs())
                timings['factor_s'] += perf_counter()-tick
                tick = perf_counter()
                delta.data = factor*residual
                timings['linear_s'] += perf_counter()-tick
                del factor
                initial = state.vec.FV().NumPy().copy()
                for backtrack in range(13):
                    fraction = 2.**(-backtrack)
                    state.vec.FV().NumPy()[:] = initial-fraction*delta.FV().NumPy()
                    trial = residual_norm()
                    if np.isfinite(trial) and (trial <= cutoff or trial <= (1-1e-4*fraction)*norm):
                        norm = trial
                        break
                else:
                    raise RuntimeError(f'NGSolve line search failed at step {step}')
                iterations += 1
            if not np.isfinite(norm) or norm > cutoff:
                raise RuntimeError(f'NGSolve failed Newton convergence at step {step}')
            older.vec.data = previous.vec
            previous.vec.data = state.components[0].vec
            tick = perf_counter()
            un, pn = _native(mesh, state, grid)
            native.append(un, pn)
            task_thread_peak = max(task_thread_peak, len(os.listdir('/proc/self/task')))
            row = dict(step=step, time_s=time, corrections=iterations, residual=norm)
            timings['output_s'] += perf_counter()-tick
            rows.append(row)
            progress.write(json.dumps(row)+'\n')
            if step % checkpoint_every == 0 or step == spec['last']:
                tick = perf_counter()
                _save(output/f'checkpoint_{step:06d}.npz', contract=json.dumps(identity | dict(completed_step=step)),
                      state=state.vec.FV().NumPy(), previous=previous.vec.FV().NumPy(), older=older.vec.FV().NumPy())
                timings['serialization_s'] += perf_counter()-tick
    if len(indices) <= 32:
        tick = perf_counter()
        _, output_u, output_p = zip(*native.frames(indices), strict=True)
        _save(output/'fields.npz', times=np.asarray(indices)*grid.dt,
              velocity=np.asarray(output_u), pressure=np.asarray(output_p))
        timings['serialization_s'] += perf_counter()-tick
    write_json(output/'ngsolve.json', dict(spec=spec, history=history, version=ng.__version__, rows=rows,
               native={name: file_sha256(path) for name, path in native.paths.items()}, timing=timings,
               observed_task_threads=task_thread_peak, ngsolve_program_sha256=file_sha256(__file__),
               **_metadata(grid, started, [])))
