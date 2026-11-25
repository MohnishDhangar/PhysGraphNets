"""Plots read from the same fields delivered to the viewer."""
import numpy as np

from physgraph.fem.thermal_transfer import sample_fields
from physgraph.io.thermal_archive import read_thermal_archive


def plot_thermal_archive(coarse_path, fine_path, output):
    import matplotlib.pyplot as plt

    meta, fine = read_thermal_archive(fine_path)
    _, coarse = read_thermal_archive(coarse_path)
    fields = fine['temperature'][-1]
    final_time = fine['temperature_time'][-1]
    previous = int(np.argmin(np.abs(coarse['temperature_time']-final_time)))
    if not np.isclose(coarse['temperature_time'][previous], final_time, rtol=0., atol=1e-12):
        raise ValueError('no shared final plot time')
    coarse_on_fine = sample_fields(coarse['points'], coarse['triangles'], coarse['triangles'],
                                   coarse['temperature'][previous], fine['points'], 1)
    # Subdivide each P2 triangle into four display triangles using all six DOFs.
    p2_triangles = fine['velocity_connectivity'][:, [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    for ax, points, triangles, data, title, units, cmap in (
        (axes[0, 0], fine['points'], fine['triangles'], fields,
         'Fine temperature', 'K', 'inferno'),
        (axes[0, 1], fine['velocity_points'], p2_triangles.reshape(-1, 3),
         np.linalg.norm(fine['velocity'][-1], axis=1), 'Fine speed (display subdivision)', 'm/s', 'viridis'),
        (axes[1, 0], fine['points'], fine['triangles'], coarse_on_fine-fields,
         'Transferred coarse minus fine', 'K', 'coolwarm'),
    ):
        image = ax.tripcolor(*points.T, triangles, data, shading='gouraud', cmap=cmap)
        ax.set(title=title, xlabel='x (m)', ylabel='y (m)', aspect='equal')
        fig.colorbar(image, ax=ax, label=units)
    ax = axes[1, 1]
    ix = meta['boundary_tags'].index('top')
    for label, run in [('coarse', coarse), ('fine', fine)]:
        ax.plot(run['heat_flux_time'], run['outward_dirichlet_reaction'][:, ix], label=label)
    ax.set(title='Top wall conductive reaction', xlabel='Time (s)', ylabel='Outward heat (W/m)')
    ax.legend()
    fig.suptitle(f'Heated channel at {final_time:g} s · {len(coarse["triangles"])} / {len(fine["triangles"])} triangles')
    fig.savefig(output, dpi=160)
    plt.close(fig)
