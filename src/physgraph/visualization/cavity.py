"""Field and wall-heat summaries for the side-heated cavity."""
import numpy as np

from physgraph.fem.thermal_transfer import sample_fields


def plot_cavity(trajectory, reference, path):
    import matplotlib.pyplot as plt

    flow, heat = trajectory.flow, trajectory.thermal
    mesh = flow.space.mesh
    grid = np.linspace(0., 1., 61)
    x, y = np.meshgrid(grid, grid)
    points = np.column_stack((x.ravel(), y.ravel()))
    velocity = sample_fields(mesh.nodes, mesh.triangles, flow.space.cells, flow.velocity[-1], points, 2)
    ux, uy = (velocity[:, i].reshape(x.shape) for i in range(2))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout='constrained')
    ax = axes[0]
    image = ax.tripcolor(*mesh.nodes.T, mesh.triangles, heat.temperature[-1],
                         shading='gouraud', cmap='inferno', vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, label='Dimensionless temperature')
    ax.set(title='Temperature', xlabel='x / L', ylabel='y / L', aspect='equal')
    ax = axes[1]
    speed = np.hypot(ux, uy)
    streams = ax.streamplot(grid, grid, ux, uy, color=speed, cmap='viridis', density=1.5)
    fig.colorbar(streams.lines, ax=ax, label='Speed in α / L')
    ax.set(title='Velocity streamlines', xlabel='x / L', ylabel='y / L', aspect='equal')
    ax = axes[2]
    steps = heat.times[1:]
    ax.plot(steps, [-row['outward_dirichlet_reaction']['left'] for row in heat.diagnostics],
            label='Hot-wall reaction')
    ax.plot(steps, [-row['outward_conductive_gradient']['left'] for row in heat.diagnostics],
            label='Hot-wall gradient')
    ax.axhline(reference['nu_hot_gradient'], color='0.4', linestyle='--', label='de Vahl Davis')
    ax.set(title='Hot-wall heat transfer', xlabel='Time in L² / α', ylabel='Nusselt number')
    ax.legend(fontsize=8)
    fig.suptitle(f'Side-heated cavity · Ra = 10³ · Pr = 0.71 · {len(mesh.triangles):,} triangles')
    fig.savefig(path, dpi=155)
    plt.close(fig)
