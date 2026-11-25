"""Boundary-conforming P1 trial functions and mesh graph energy moments."""
from dataclasses import dataclass
import math

import numpy as np
from numpy.polynomial.legendre import legvander
import torch

from physgraph.fem.boundary import exterior_edges, partition_boundary
from physgraph.losses.weak_form import prepare_weak_form


@dataclass(frozen=True)
class RitzGraph:
    operator: object
    offset: torch.Tensor
    basis: torch.Tensor
    stiffness: torch.Tensor
    load: torch.Tensor


def trial_values(nodes, degree, sine_modes):
    xy = (nodes-nodes.min(axis=0))/np.ptp(nodes,axis=0)
    x, y = xy.T
    a, b = (legvander(axis,degree) for axis in (2*x-1,2*y-1))
    columns = [a[:,i]*b[:,d-i] for d in range(1,degree+1) for i in range(d+1)]
    columns.extend(np.sin(i*math.pi*x)*np.sin(j*math.pi*y)
                   for i in range(1,sine_modes+1) for j in range(1,sine_modes+1))
    return np.column_stack(columns)


def _trace_extension(mesh, problem, fields):
    """Extend all prescribed facet traces with shared interpolation weights."""
    neumann = {tuple(e) for e in partition_boundary(mesh,problem.boundary).neumann_edges}
    facets = np.array([edge for edge in exterior_edges(mesh) if tuple(edge) not in neumann])
    a,b = (mesh.nodes[facets[:,i]] for i in (0,1))
    tangent = b-a
    length = np.linalg.norm(tangent,axis=1)
    floor = np.finfo(float).eps*np.linalg.norm(np.ptp(mesh.nodes,axis=0))
    extension = np.empty_like(fields)
    block = max(1,min(128,65536//len(a)))
    for start in range(0,len(fields),block):
        section = slice(start,start+block)
        d = mesh.nodes[section,None]-a
        t = np.clip(np.einsum('nfi,fi->nf',d,tangent)/length**2,0.,1.)
        dist = np.maximum(np.linalg.norm(d-t[:,:,None]*tangent,axis=2),floor)
        weights = (dist.min(axis=1,keepdims=True)/dist)**2*length
        weights /= weights.sum(axis=1,keepdims=True)
        extension[section] = (weights*(1-t)) @ fields[facets[:,0]] + (weights*t) @ fields[facets[:,1]]
    return torch.from_numpy(extension)


def prepare_ritz_graph(mesh, problem, *, degree, sine_modes, padded_width=None):
    """Project element and boundary integrals without solving a PDE."""
    op = prepare_weak_form(mesh,problem,energy_limit=0)
    b = torch.from_numpy(trial_values(mesh.nodes,degree,sine_modes))
    if padded_width is not None:
        if padded_width < b.shape[1]:
            raise ValueError('trial width cannot exceed the shared model width')
        b = torch.nn.functional.pad(b,(0,padded_width-b.shape[1]))
    extension = _trace_extension(mesh,problem,torch.column_stack((op.values,b)).numpy())
    offset = op.constrain(extension[:,0])
    basis = torch.where(op.prescribed[:,None],0.,b-extension[:,1:]).contiguous()
    element = basis[op.triangles]
    applied = torch.bmm(op.matrices,element)
    stiffness = element.reshape(-1,basis.shape[1]).T @ applied.reshape(-1,basis.shape[1])
    residual = op.residual(offset,free_only=False)
    load = -basis.T @ residual
    return RitzGraph(op,offset,basis,(stiffness+stiffness.T)/2,load)


def basis_options(family, basis, family_basis):
    """Resolve a family's dictionary and any trailing model padding."""
    chosen = family_basis.get(family,basis)
    degree = basis['degree']
    rank = degree*(degree+3)//2+basis['sine_modes']**2
    return dict(chosen,padded_width=rank if chosen != basis else None)


def whiten_moments(matrices, loads, transforms):
    """Transform batches of projected weak operators and right-hand sides."""
    return (transforms.transpose(1,2) @ matrices @ transforms,
            (transforms @ loads.unsqueeze(-1)).squeeze(-1))
