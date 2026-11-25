"""Independent FEM error metrics for a raw scalar nodal field."""
import numpy as np

from physgraph.evaluation.pignn_analysis import relative_quadratic
from physgraph.fem.geometry import element_geometry


def fem_errors(mesh, values, fem):
    areas,gradients = zip(*(element_geometry(mesh.nodes[tri]) for tri in mesh.triangles))
    delta = values-fem.values
    error_grad = np.einsum('ei,eid->ed',delta[mesh.triangles],np.asarray(gradients))
    reference_grad = np.einsum('ei,eid->ed',fem.values[mesh.triangles],np.asarray(gradients))
    e2 = (areas*(error_grad**2).sum(1)).sum()
    r2 = (areas*(reference_grad**2).sum(1)).sum()
    boundary = fem.assembly.boundary.dirichlet_nodes
    return dict(relative_fem_l2=relative_quadratic(values,fem.values,fem.assembly.mass),
                relative_fem_h1=float(np.sqrt(e2/max(r2,1e-24))),
                max_dirichlet_error=float(np.abs(delta[boundary]).max()))
