"""Numerical tripwires and direct nodal optimization controls for scalar PIGNN."""
from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, eigsh
import torch

from physgraph.datasets.pignn import build_instance
from physgraph.evaluation.pignn_analysis import relative_quadratic
from physgraph.fem.elliptic import solve
from physgraph.losses.weak_form import prepare_weak_form


def tripwire(specification):
    """A mixed-boundary affine patch with constant conductivity and zero reaction."""
    identity, mesh, case = build_instance(specification, 3)
    weak = prepare_weak_form(mesh, case.problem)
    fem = solve(mesh, case.problem)
    nodes = torch.tensor(case.reference.exact(mesh.nodes), requires_grad=True)
    gradient, = torch.autograd.grad(weak.potential(nodes), nodes)
    matrix = fem.assembly.stiffness
    delta = torch.rand(len(nodes), generator=torch.Generator().manual_seed(1), dtype=nodes.dtype)
    guess = (nodes.detach()+delta).requires_grad_()
    objective = weak.loss(guess, 'potential')
    derivative, = torch.autograd.grad(objective, guess)
    finite_difference = (weak.loss(guess+1e-5*delta, 'potential')-
                         weak.loss(guess-1e-5*delta, 'potential'))/(2e-5)
    weak32 = replace(weak, **{name: getattr(weak, name).float()
                     for name in ('matrices', 'loads', 'boundary_load', 'values', 'mass')}, cholesky=None)
    guess32 = guess.detach().float().requires_grad_()
    derivative32, = torch.autograd.grad(weak32.potential(guess32), guess32)
    raw64, = torch.autograd.grad(weak.potential(guess), guess)
    const = float(np.max(np.abs(matrix @ np.ones(len(nodes)))))
    symmetry = float(np.max(np.abs((matrix-matrix.T).data), initial=0))
    smallest_free = float(eigsh(fem.reduced.matrix, k=1, which='SA', return_eigenvectors=False)[0])
    gap = abs(float((objective-weak.loss(torch.tensor(fem.values), 'potential')-
                     weak.loss(guess, 'energy')).detach()))
    values = dict(identity=identity, nodes=len(nodes), elements=len(mesh.triangles),
                  residual=float(weak.residual(nodes).detach().abs().max()),
                  gradient=float(gradient.abs().max()), null_constant=const, symmetry=symmetry,
                  smallest_free_eigenvalue=smallest_free, minimizer_max_error=float(np.max(np.abs(fem.values-nodes.detach().numpy()))),
                  dense_energy_gap_error=gap, boundary_gradient=float(derivative[weak.prescribed].abs().max()),
                  boundary_error=float((weak.constrain(guess)[weak.prescribed]-weak.values[weak.prescribed]).detach().abs().max()),
                  finite_difference_error=abs(float((finite_difference-derivative.dot(delta)).detach())),
                  fp32_gradient_relative=float((derivative32.double()-raw64).norm()/raw64.norm()))
    passed = (max(values[k] for k in ('residual','gradient','null_constant','symmetry',
                  'minimizer_max_error','dense_energy_gap_error')) < 2e-10
              and smallest_free > 0 and values['finite_difference_error'] < 1e-7
              and values['fp32_gradient_relative'] < 1e-5 and values['boundary_gradient'] == values['boundary_error'] == 0.)
    return values | {'passed': bool(passed)}


def direct_optimization(specification, resolution, cap):
    identity, mesh, case = build_instance(specification, resolution)
    weak = prepare_weak_form(mesh, case.problem, energy_limit=0)
    fem = solve(mesh, case.problem)
    free = weak.free.numpy()
    matrix, mass = fem.reduced.matrix, fem.assembly.mass
    start = weak.constrain(torch.zeros_like(weak.values)).numpy()

    def l2(values):
        return relative_quadratic(values, fem.values, mass)

    outputs = []
    for norm in ('mass', 'potential'):
        for method in ('Adam', 'L-BFGS', 'CG'):
            began = perf_counter()
            trajectory = [l2(start)]
            status = 0
            evaluations = 0
            if method == 'CG':
                rhs = fem.reduced.rhs
                if norm == 'potential':
                    hessian = matrix
                else:
                    diagonal = weak.mass[weak.free].numpy()
                    hessian = LinearOperator(matrix.shape, matvec=lambda x: matrix @ ((matrix@x)/diagonal))
                    rhs = matrix @ (rhs/diagonal)

                def record(free_values):
                    values = start.copy()
                    values[free] = free_values
                    trajectory.append(l2(values))

                _, status = cg(hessian, rhs, x0=start[free], rtol=1e-10, maxiter=cap[method], callback=record)
            else:
                values = torch.tensor(start, requires_grad=True)
                optimizer = (torch.optim.Adam([values], lr=.05) if method == 'Adam'
                             else torch.optim.LBFGS([values], history_size=15, max_iter=1, line_search_fn='strong_wolfe'))

                def closure():
                    nonlocal evaluations
                    optimizer.zero_grad()
                    loss = weak.loss(values, norm)
                    loss.backward()
                    evaluations += 1
                    return loss

                for _ in range(cap[method]):
                    optimizer.step(closure)
                    trajectory.append(l2(values.detach().numpy()))
            first = next((step for step, error in enumerate(trajectory) if error <= .05), None)
            outputs.append(dict(identity=identity, resolution=resolution, nodes=len(mesh.nodes),
                                triangles=len(mesh.triangles), free_dofs=len(free), objective=norm, method=method,
                                class_='C', iterations_to_l2_005=first, l2=trajectory[-1], history=trajectory,
                                iterations=len(trajectory)-1, objective_evaluations=evaluations, seconds=perf_counter()-began,
                                solver_status=int(status)))
    return outputs
