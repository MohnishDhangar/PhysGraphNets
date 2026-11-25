"""Saved P1 fields, gradient-error and residual maps; no generated physics."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from physgraph.fem.geometry import element_geometry


def diagnostic_figure(path, mesh, prediction, reference, residual):
    gradient_error = []
    for tri in mesh.triangles:
        _, basis = element_geometry(mesh.nodes[tri])
        gradient_error.append(np.linalg.norm((prediction[tri]-reference[tri]) @ basis))
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), constrained_layout=True)
    coordinates, triangles = mesh.nodes, mesh.triangles
    low, high = min(prediction.min(), reference.min()), max(prediction.max(), reference.max())
    fields = [reference, prediction, np.abs(prediction-reference), np.asarray(gradient_error), np.abs(residual)]
    for i, (ax, field, title) in enumerate(zip(axes, fields, ('FEM', 'PIGNN', 'Absolute error', 'Gradient error', 'Free-node residual'))):
        kwargs = {'vmin': low, 'vmax': high} if i < 2 else {}
        plot = ax.tripcolor(coordinates[:, 0], coordinates[:, 1], triangles, field, shading='flat', **kwargs)
        ax.set_aspect('equal'); ax.set_title(title); fig.colorbar(plot, ax=ax)
    fig.savefig(path, dpi=180); plt.close(fig)
