"""Scientific figures drawn directly from the measured meshes and traversal records."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .quality import cell_sets

INK = "#142e45"
GRAY = "#486479"
TEAL = "#078576"
RED = "#c44928"
SAND = "#ffd9a8"
NAMES = dict(
    circle="Circle",
    ellipse="Ellipse",
    ellipse_rot="Ellipse · 28°",
    square="Square",
    rectangle="Rectangle",
    rectangle_rot="Rectangle · 32°",
    rounded="Rounded rectangle",
    hexagon="Hexagon",
    concave="Concave U",
    harmonic="Harmonic outline",
    naca0012="NACA 0012",
    polyline="Closed polyline",
)


def _save(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)


def _mesh(ax, m, case, bounds, width=0.42, highlight=False):
    x0, x1, y0, y1 = bounds
    edges, _, layer, *_ = cell_sets(m)
    segments = m.nodes[edges]
    ax.add_collection(
        LineCollection(segments, colors=GRAY, linewidths=width, alpha=0.78)
    )
    if highlight:
        from matplotlib.collections import PolyCollection

        ax.add_collection(
            PolyCollection(
                m.nodes[m.triangles[layer]],
                facecolors=SAND,
                edgecolors=RED,
                linewidths=0.56,
                zorder=3,
            )
        )
    p = case.boundary
    ax.fill(*p.T, facecolor=INK, edgecolor=TEAL, linewidth=0.9, zorder=4)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    ax.tick_params(colors=GRAY, labelsize=8, length=3)
    for spine in ax.spines.values():
        spine.set_color("#c1ccd1")


def atlas(meshes, cases, out):
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.7))
    fig.subplots_adjust(wspace=0.12, hspace=0.39, top=0.89)
    fig.text(
        0.125,
        0.982,
        "Twelve obstacle outlines on a common physical scale",
        color=INK,
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.125,
        0.939,
        "Recipe A   /   240 × 170 mm window   /   solid in navy   /   first fluid cells in orange",
        color=GRAY,
        fontsize=11,
    )
    for (key, label), ax in zip(NAMES.items(), axes.flat, strict=True):
        name = key + "-A"
        _mesh(ax, meshes[name], cases[name], (0.08, 0.32, 0.115, 0.285), 0.32, True)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, color=INK, loc="left", fontsize=10.5, weight="bold")
    _save(fig, out / "atlas.png")


def mesh_views(meshes, cases, out):
    fig = plt.figure(figsize=(12, 8.3), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=(1.0, 1.4, 1.05))
    fig.suptitle(
        "Concave obstacle    /    fitted boundaries and downstream resolution",
        fontsize=16,
        color=INK,
        weight="bold",
    )
    a = "concave-A"
    for pos, name, bounds, title, width in [
        (grid[0, :], a, (0, 2.2, 0, 0.41), "Full domain · metres", 0.26),
        (grid[1, 0], a, (0.09, 0.31, 0.11, 0.29), "A    Frontal-Delaunay", 0.44),
        (grid[1, 1], "concave-B", (0.09, 0.31, 0.11, 0.29), "B    Delaunay", 0.44),
        (grid[1, 2], a, (0.17, 0.22, 0.185, 0.226), "Re-entrant corner · A", 0.76),
        (grid[2, :], a, (0.215, 1.15, 0.1, 0.3), "Downstream corridor · A", 0.47),
    ]:
        ax = fig.add_subplot(pos)
        _mesh(ax, meshes[name], cases[name], bounds, width, True)
        ax.set_title(title, loc="left", color=INK, fontsize=11, weight="bold")
        if pos == grid[2, :]:
            ax.scatter(
                [0.35, 0.50, 0.70],
                [0.2] * 3,
                color=RED,
                edgecolor="white",
                s=39,
                zorder=5,
            )
    _save(fig, out / "mesh_views.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    for ax, letter, title in zip(
        axes, ["A", "E"], ["Baseline", "Smaller corner target"], strict=True
    ):
        key = "naca0012-" + letter
        _mesh(ax, meshes[key], cases[key], (0.289, 0.306, 0.195, 0.205), 0.55, True)
        ax.set_title(title + " · " + letter, color=INK, weight="bold", loc="left")
    fig.suptitle(
        "NACA 0012    /    trailing-edge detail in metres",
        color=INK,
        fontsize=15,
        weight="bold",
    )
    _save(fig, out / "trailing_edge.png")


def graph_views(graphs, out):
    names = [n for n in NAMES if n + "-R" in graphs]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    y = np.arange(len(names))
    for axis, metric in [
        (ax, lambda v: v["probe_hops"][-1]),
        (bx, lambda v: v["fraction"]["15"] * 100),
    ]:
        first = [metric(graphs[n + "-A"]) for n in names]
        second = [metric(graphs[n + "-R"]) for n in names]
        axis.hlines(y, first, second, color="#b3bec8", lw=2.5)
        for v, color, key in [(first, TEAL, "A"), (second, RED, "Red split")]:
            axis.scatter(v, y, s=55, color=color, label=key, zorder=3)
        axis.set_yticks(y, [NAMES[n] for n in names] if axis == ax else [])
        axis.set_ylim(len(names) - 0.55, -0.55)
        axis.set_xlim(left=0)
        axis.grid(axis="x", color="#e1eaef")
        axis.tick_params(length=0, labelcolor=GRAY, labelsize=10, pad=7)
        axis.spines[:].set_visible(False)
    ax.set_title("Hops to the far wake probe", loc="left", color=INK, weight="bold")
    bx.set_title("Vertices within 15 hops (%)", loc="left", color=INK, weight="bold")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, -0.28), frameon=False)
    fig.suptitle(
        "Uniform subdivision changes the reach of a local graph",
        color=INK,
        weight="bold",
        fontsize=15,
    )
    _save(fig, out / "graph_reach.png")
