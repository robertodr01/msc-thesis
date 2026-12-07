"""Indexed molecular comparisons with one layout across candidate states."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

BOND_STYLES = {
    1: ("single", "tab:blue", "-"),
    2: ("double", "tab:orange", "-"),
    3: ("triple", "tab:green", "-"),
    4: ("aromatic", "tab:purple", "--"),
}


def plot_bond_panels(types, panels, path):
    angles = np.linspace(0, 2 * np.pi, len(types), endpoint=False)
    positions = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.5), squeeze=False)
    for ax, (title, adjacency) in zip(axes[0], panels.items(), strict=True):
        for i, j in zip(*np.nonzero(np.triu(adjacency, 1)), strict=True):
            bond = int(adjacency[i, j])
            _, color, style = BOND_STYLES[bond]
            ax.plot(*positions[[i, j]].T, color=color, linestyle=style, lw=2)
        ax.scatter(*positions.T, color="white", edgecolor="black", s=250, zorder=3)
        for (x, y), atom in zip(positions, types, strict=True):
            ax.text(x, y, "CNOF"[atom], ha="center", va="center", zorder=4)
        ax.set(title=title, aspect="equal")
        ax.axis("off")
    fig.legend(
        handles=[
            Line2D([], [], color=color, linestyle=style, label=label)
            for label, color, style in BOND_STYLES.values()
        ],
        loc="lower center",
        ncol=4,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)
