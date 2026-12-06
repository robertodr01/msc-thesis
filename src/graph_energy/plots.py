"""Headless plots for experiment logs and sampled molecular trajectories."""

import csv

import matplotlib
import networkx as nx
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


def plot_metrics(rows, output, baseline=None):
    if rows is None:
        with (output / "trajectory.csv").open() as handle:
            rows = list(csv.DictReader(handle))
    keys = (
        "mean_energy",
        "bce",
        "roc_auc",
        "average_precision",
        "gradient_norm",
        "seconds_per_graph",
    )
    reference = {}
    if baseline:
        with baseline.open() as handle:
            reference = next(csv.DictReader(handle))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for axis, key in zip(axes.flat, keys, strict=True):
        values = [
            (int(row["step"]), float(row[key]))
            for row in rows
            if row[key] is not None and row[key] != ""
        ]
        if values:
            axis.plot(*zip(*values, strict=True), marker="o", label=rows[0]["kind"])
        if reference.get(key):
            axis.axhline(float(reference[key]), linestyle="--", label="direct baseline")
            axis.legend()
        axis.set(xlabel="Refinement step", title=key.replace("_", " "))
    fig.savefig(output / "refinement_metrics.png", dpi=150)
    plt.close(fig)
    keys = (
        "mean_energy",
        "positive_probability",
        "negative_probability",
        "recall",
        "average_precision",
    )
    if "positive_probability" in rows[0]:
        fig, axes = plt.subplots(1, len(keys), figsize=(16, 3), constrained_layout=True)
        for axis, key in zip(axes, keys, strict=True):
            points = [
                (int(row["step"]), float(row[key]))
                for row in rows
                if row.get(key) not in (None, "")
            ]
            if points:
                axis.plot(*zip(*points, strict=True))
            axis.set(xlabel="Refinement step", title=key.replace("_", " "))
        fig.savefig(output / "class_diagnostics.png", dpi=150)
        plt.close(fig)
    logs = sorted(output.glob("lightning/version_*/metrics.csv"), key=lambda p: p.stat().st_mtime)
    if logs:
        with logs[-1].open() as handle:
            metrics = list(csv.DictReader(handle))
        fig, axis = plt.subplots()
        for key in ("train_bce", "val_bce"):
            points = [(int(row["epoch"]), float(row[key])) for row in metrics if row.get(key)]
            if points:
                axis.plot(*zip(*points, strict=True), label=key)
        axis.set(xlabel="Epoch", ylabel="BCE")
        axis.legend()
        fig.savefig(output / "loss.png", dpi=150)
        plt.close(fig)


def plot_examples(examples, output, overview_steps=None):
    colors = {
        "Observed": "black",
        "Missing": "tab:orange",
        "Recovered": "tab:green",
        "False positive": "tab:red",
    }
    for index, (target, context, atom_types, trajectory) in enumerate(examples):
        n = len(atom_types)
        steps = list(trajectory)
        selected = sorted({steps[0], steps[len(steps) // 2], steps[-1]})
        panels = [("Target", target), ("Context", context)]
        panels += [(f"Step {step}", trajectory[step] >= 0.5) for step in selected]
        fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3))
        layout = nx.circular_layout(range(n))
        for axis, (title, prediction) in zip(axes, panels, strict=True):
            graph = nx.from_numpy_array(np.zeros((n, n)))
            for i, j in zip(*np.triu_indices(n, 1), strict=True):
                label = None
                if context[i, j]:
                    label = "Observed"
                elif target[i, j]:
                    label = (
                        "Recovered"
                        if title.startswith("Step") and prediction[i, j]
                        else ("Missing")
                    )
                elif prediction[i, j]:
                    label = "False positive"
                if label:
                    style = "dashed" if label == "Missing" and title != "Target" else "solid"
                    graph.add_edge(i, j, color=colors[label], style=style)
            nx.draw(
                graph,
                pos=layout,
                ax=axis,
                with_labels=True,
                labels={i: "CNOF"[kind] for i, kind in enumerate(atom_types)},
                node_color="lightblue",
                edge_color=[item["color"] for _, _, item in graph.edges(data=True)],
                style=[item["style"] for _, _, item in graph.edges(data=True)],
            )
            axis.set_title(title)
        fig.legend(
            [Line2D([0], [0], color=color) for color in colors.values()],
            list(colors),
            loc="lower center",
            ncol=4,
        )
        fig.savefig(output / f"molecule_{index}.png", dpi=150)
        plt.close(fig)
        steps = list(trajectory)
        overview = [step for step in (overview_steps or steps) if step in trajectory]
        selected = sorted({overview[0], overview[len(overview) // 2], overview[-1]})
        for suffix, panel_steps in (("", selected), ("_all_steps", steps)):
            panels = [("Target", target), ("Context", context)]
            panels += [(f"Step {step}", trajectory[step] >= 0.5) for step in panel_steps]
            columns = min(7, len(panels))
            rows = (len(panels) + columns - 1) // columns
            fig, axes = plt.subplots(rows, columns, figsize=(3 * columns, 3 * rows), squeeze=False)
            for axis in axes.flat[len(panels) :]:
                axis.set_visible(False)
            layout = nx.circular_layout(range(n))
            for axis, (title, prediction) in zip(axes.flat[: len(panels)], panels, strict=True):
                graph = nx.from_numpy_array(np.zeros((n, n)))
                for i, j in zip(*np.triu_indices(n, 1), strict=True):
                    label = None
                    if context[i, j]:
                        label = "Observed"
                    elif target[i, j]:
                        label = (
                            "Recovered"
                            if title.startswith("Step") and prediction[i, j]
                            else ("Missing")
                        )
                    elif prediction[i, j]:
                        label = "False positive"
                    if label:
                        style = "dashed" if label == "Missing" and title != "Target" else "solid"
                        graph.add_edge(i, j, color=colors[label], style=style)
                nx.draw(
                    graph,
                    pos=layout,
                    ax=axis,
                    with_labels=True,
                    labels={i: "CNOF"[kind] for i, kind in enumerate(atom_types)},
                    node_color="lightblue",
                    edge_color=[item["color"] for _, _, item in graph.edges(data=True)],
                    style=[item["style"] for _, _, item in graph.edges(data=True)],
                )
                axis.set_title(title)
            fig.legend(
                [Line2D([0], [0], color=color) for color in colors.values()],
                list(colors),
                loc="lower center",
                ncol=4,
            )
            fig.savefig(output / f"molecule_{index}{suffix}.png", dpi=150)
            plt.close(fig)
