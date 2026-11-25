"""Geometry-only extension of the prescribed P1 trace into the mesh."""
import numpy as np
import torch

from physgraph.fem.boundary import exterior_edges, partition_boundary


def dirichlet_lift(mesh, boundary, operator):
    """Return boundary mean, centered lift, and a vanishing decoder envelope.

    Interpolate the P1 trace at closest segment points and take a convex,
    inverse-squared-distance average weighted by facet length. The nearest
    segment distance tends to zero at the prescribed trace. No elliptic
    system is assembled or solved here. Blocks bound the workspace size.
    """
    part = partition_boundary(mesh, boundary)
    neumann = {tuple(edge) for edge in part.neumann_edges}
    facets = np.array([edge for edge in exterior_edges(mesh) if tuple(edge) not in neumann])
    ends = mesh.nodes[facets]
    a, b = ends[:, 0], ends[:, 1]
    tangent = b-a
    length = np.linalg.norm(tangent, axis=1)
    g = operator.values.numpy()[facets]
    mean = float(length @ g.mean(axis=1)/length.sum())
    g = g-mean
    domain = np.linalg.norm(np.ptp(mesh.nodes, axis=0))
    centered = np.empty(len(mesh.nodes))
    envelope = np.empty_like(centered)
    block = max(1, min(128, 65536//len(a)))
    for start in range(0, len(centered), block):
        sl = slice(start, start+block)
        delta = mesh.nodes[sl, None]-a[None, :]
        fraction = np.clip(np.einsum('nfi,fi->nf', delta, tangent)/length**2, 0., 1.)
        distance = np.linalg.norm(delta-fraction[:, :, None]*tangent, axis=2)
        nearest = distance.min(axis=1)
        safe = np.maximum(distance, np.finfo(float).eps*domain)
        weights = (safe.min(axis=1, keepdims=True)/safe)**2*length
        trace = g[:, 0]+fraction*(g[:, 1]-g[:, 0])
        centered[sl] = (weights*trace).sum(1)/weights.sum(1)
        envelope[sl] = nearest/(nearest+0.15*domain)
    prescribed = operator.prescribed.numpy()
    centered[prescribed] = operator.values.numpy()[prescribed]-mean
    envelope[prescribed] = 0.
    return mean, centered, envelope


def reconstruct_prediction(field, lift, prescribed, values):
    """Introduce the prescribed extension before returning the physical field."""
    if lift is None:
        return field
    return torch.where(prescribed, values, lift[:, 0]+lift[:, 1]*field)
