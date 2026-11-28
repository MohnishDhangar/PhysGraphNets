"""Native P1 pressure fields for the median and worst finer-mesh cells."""
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import numpy as np


def plot_pressure_comparison(output, summary, examples, cases):
    candidate = [r for r in summary if r['kind'] == 'pressure_patch'
                 and r['error_ratios'].get('pressure_l2') is not None]
    if not candidate:
        return
    finest = max(row['fine'] for row in candidate)
    ordered = sorted((r for r in candidate if r['fine'] == finest),
                     key=lambda r: r['error_ratios']['pressure_l2'])
    kinds = ('interpolation', 'archived_scaled_projected', 'pressure_control', 'pressure_patch')
    titles = ('FE interpolation', 'Archived scaled model', 'Head without patch', 'Head with patch')
    for label, row in [('representative', ordered[len(ordered)//2]), ('worst', ordered[-1])]:
        identity, seed = row['identity'], row['seed']
        fine = cases[identity][1]
        step = len(fine.pressure)-1
        mesh = fine.space.mesh
        reference = fine.pressure[step]
        fields = [examples[seed][kind][identity, step] for kind in kinds]
        grid = Triangulation(*mesh.nodes.T, triangles=mesh.triangles)
        vmax = max(float(np.max(np.abs(ref))) for ref in [reference, *fields])
        errors = [field-reference for field in fields]
        emax = max(float(np.max(np.abs(error))) for error in errors)
        fig, axes = plt.subplots(2, 5, figsize=(13, 5), constrained_layout=True)
        for ax, title, field in zip(axes[0], ('Fine FEM', *titles), (reference, *fields)):
            colors = ax.tripcolor(grid, field, shading='gouraud', cmap='coolwarm', vmin=-vmax, vmax=vmax)
            ax.set_title(title)
        axes[1, 0].set_visible(False)
        for ax, error in zip(axes[1, 1:], errors):
            differences = ax.tripcolor(grid, error, shading='gouraud', cmap='coolwarm', vmin=-emax, vmax=emax)
        for ax in axes.flat:
            ax.set(aspect='equal', xticks=[], yticks=[])
        fig.colorbar(colors, ax=axes[0], label='Kinematic pressure')
        fig.colorbar(differences, ax=axes[1, 1:], label='Pressure error against FEM')
        fig.suptitle(f"Ra {row['rayleigh']:.0f}, Pr {row['prandtl']:.2f}, seed {seed}, t = {fine.times[-1]:g}")
        fig.savefig(output/f'pressure_{label}.png', dpi=140)
        plt.close(fig)
