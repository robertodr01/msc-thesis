"""Cohort tables and vector figures from completed experiment artifacts."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import yaml

from graph_ebt_rwpe.experiment import write_csv

LABELS = {
    "none": "Original EBT",
    "context": "Context RWPE",
    "candidate": "Dynamic RWPE",
    "detached": "Detached RWPE",
    "hybrid": "Hybrid RWPE",
    "matched": "Matched EBT",
    "direct": "Direct Transformer",
}
COLORS = dict(
    zip(
        LABELS,
        ("#34383f", "#0072b2", "#d55e00", "#cc79a7", "#009e73", "#a56c00", "#777777"),
        strict=True,
    )
)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def numeric(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else None


def load_runs(paths):
    return [(Path(p), json.loads((Path(p) / "run.json").read_text())) for p in paths]


def aggregate(rows, groups):
    """Sample SD across seeds. Undefined values are omitted and counted."""
    values = defaultdict(list)
    for row in rows:
        cohort = tuple(row[key] for key in groups)
        for key in row.keys() - set(groups) - {"seed", "run", "graph", "requested_budget", "step"}:
            try:
                value = numeric(row, key)
            except (TypeError, ValueError):
                continue
            if value is not None and np.isfinite(value):
                values[cohort, key].append(value)
    return [
        dict(zip(groups, group, strict=True))
        | dict(
            metric=metric,
            n=len(samples),
            mean=np.mean(samples),
            sd=np.std(samples, ddof=1) if len(samples) > 1 else None,
        )
        for (group, metric), samples in sorted(values.items())
    ]


def save(fig, path):
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def curve_grid(rows, metrics, output, *, x="step", xlabel="Refinement steps"):
    fig, axes = plt.subplots(
        (len(metrics) + 1) // 2,
        2,
        figsize=(9, 3 * ((len(metrics) + 1) // 2)),
        layout="constrained",
        squeeze=False,
    )
    for ax, (metric, label) in zip(axes.flat, metrics.items(), strict=False):
        for variant in LABELS:
            by_length = defaultdict(list)
            for row in rows:
                if row["metric"] == metric and row["variant"] == variant:
                    by_length[row.get("walk_length")].append(row)
            for k, series in by_length.items():
                series.sort(key=lambda row: float(row[x]))
                steps = [float(row[x]) for row in series]
                means = np.array([row["mean"] for row in series])
                sd = np.array([row["sd"] or 0 for row in series])
                name = LABELS[variant] + (f" (K={k})" if len(by_length) > 1 else "")
                ax.plot(
                    steps,
                    means,
                    marker="o",
                    markersize=3,
                    color=COLORS[variant],
                    label=name,
                    linestyle=("-", "--", ":", "-.")[list(by_length).index(k) % 4],
                )
                if sd.any():
                    ax.fill_between(
                        steps, means - sd, means + sd, color=COLORS[variant], alpha=0.12
                    )
        ax.set(xlabel=xlabel, ylabel=label)
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend(frameon=False, fontsize=8)
    for ax in list(axes.flat)[len(metrics) :]:
        ax.remove()
    save(fig, output)


def correlations(rows, pairs, output):
    groups = defaultdict(list)
    for row in rows:
        for x, y in pairs:
            a, b = numeric(row, x), numeric(row, y)
            if a is not None and b is not None:
                groups[
                    row["variant"],
                    row["walk_length"],
                    row["seed"],
                    row["backend"],
                    row["step"],
                    x,
                    y,
                ].append((a, b))
    results = []
    for (variant, k, seed, backend, step, x, y), values in groups.items():
        a, b = np.array(values).T
        r = np.corrcoef(a, b)[0, 1] if len(a) > 1 and np.std(a) and np.std(b) else None
        results.append(
            dict(
                variant=variant,
                walk_length=k,
                seed=seed,
                backend=backend,
                step=step,
                x=x,
                y=y,
                count=len(a),
                pearson_r=r,
            )
        )
    write_csv(output, results)


def graph_examples(path, meta, output):
    examples = json.loads((path / "examples.json").read_text())
    for example_id, example in enumerate(examples):
        candidates = example["candidates"]
        first, final = min(candidates, key=int), max(candidates, key=int)
        panels = {
            "Observed": example["context"],
            f"Candidate at step {first}": candidates[first],
            f"Candidate at step {final}": candidates[final],
            "Reconstructed": example["reconstructed"][final],
            "Target": example["target"],
        }
        n = len(example["atoms"])
        layout = nx.circular_layout(range(n))
        fig, axes = plt.subplots(1, len(panels), figsize=(12, 2.7), layout="constrained")
        for ax, (title, adjacency) in zip(axes, panels.items(), strict=True):
            adjacency = np.array(adjacency)[:n, :n]
            graph = nx.from_numpy_array(adjacency)
            weights = np.array([graph[i][j]["weight"] for i, j in graph.edges])
            nx.draw_networkx(
                graph,
                layout,
                ax=ax,
                labels=dict(enumerate("CNOF"[i] for i in example["atoms"])),
                node_color="#dceaf2",
                node_size=350,
                font_size=9,
                edge_color=[(0.1, 0.3, 0.5, 0.75 * w) for w in weights],
                width=1 + weights,
            )
            ax.set_title(title, fontsize=10)
        fig.suptitle(f"{LABELS[meta['variant']]} · seed {meta['seed']}")
        save(fig, output / f"{path.name}-molecule-{example_id}")


def example_cohort(runs):
    """Use one matched seed and one walk length for distribution and energy overlays."""
    seed = min(meta["seed"] for _, meta in runs)
    walk_length = min(
        (meta["walk_length"] for _, meta in runs if meta["seed"] == seed),
        key=lambda k: (abs(k - 8), k),
    )
    return seed, walk_length


def distribution_plots(runs, output):
    fig_grad, grad_axes = plt.subplots(2, 2, figsize=(9, 6))
    fig_grad.subplots_adjust(left=0.1, right=0.96, bottom=0.12, top=0.85, wspace=0.38, hspace=0.67)
    fig_pe, pe_axes = plt.subplots(1, 3, figsize=(11, 3.5))
    fig_pe.subplots_adjust(left=0.08, right=0.97, bottom=0.18, top=0.79, wspace=0.42)
    graph_variances = []
    seed, walk_length = example_cohort(runs)
    for figure in (fig_grad, fig_pe):
        figure.suptitle(f"Seed {seed}, K={walk_length}", fontsize=11)
    for path, meta in runs:
        variant = meta["variant"]
        color = COLORS[variant]
        label = LABELS[variant]
        selected = (meta["seed"], meta["walk_length"]) == (seed, walk_length)
        with np.load(path / "diagnostics.npz") as arrays:
            steps = sorted(int(key.split("_")[-1]) for key in arrays if key.startswith("nodes_"))
            for step in sorted({steps[0], steps[-1]}) if selected else ():
                suffix = f"_{step}"
                if f"gradient{suffix}" not in arrays:
                    continue
                mask, target, grad = (
                    arrays[f"{key}{suffix}"] for key in ("mask", "target", "gradient")
                )
                for cls in (0, 1):
                    axes = grad_axes[cls, int(step != steps[0])]
                    values = grad[mask & (target == cls)]
                    if len(values):
                        axes.hist(
                            values, bins=40, density=True, histtype="step", color=color, label=label
                        )
                    axes.set(
                        xlabel="Energy gradient",
                        ylabel="Density",
                        title=f"{'Missing edges' if cls else 'Non-edges'}, step {step}",
                    )
            for step in steps:
                nodes = arrays[f"nodes_{step}"]
                for panel, source in enumerate(("context", "candidate", "target")):
                    pe = arrays[f"{source}_rwpe_{step}"]
                    means = (pe * nodes[..., None]).sum(1) / nodes.sum(1, keepdims=True)
                    for k, variance in enumerate(np.var(means, axis=0), 1):
                        graph_variances.append(
                            meta
                            | dict(
                                step=step,
                                source=source,
                                walk=k,
                                across_graph_variance=variance,
                            )
                        )
                    if selected and (
                        step == steps[0] or (source == "candidate" and step == steps[-1])
                    ):
                        ax = pe_axes[panel]
                        valid_values = pe[nodes]
                        ax.plot(
                            np.arange(1, pe.shape[-1] + 1),
                            np.median(valid_values, axis=0),
                            color=color,
                            linestyle="--" if step else "-",
                            label=f"{label}, step {step}",
                        )
                        low, high = np.quantile(valid_values, [0.1, 0.9], axis=0)
                        ax.fill_between(
                            np.arange(1, pe.shape[-1] + 1), low, high, color=color, alpha=0.07
                        )
                        ax.set(
                            title=source.capitalize(),
                            xlabel="Walk length",
                            ylabel="Return probability",
                        )
    for fig, axes, name in (
        (fig_grad, grad_axes, "gradient_distributions"),
        (fig_pe, pe_axes, "rwpe_distributions"),
    ):
        for ax in axes.flat:
            if ax.has_data():
                ax.legend(frameon=False, fontsize=6)
        save(fig, output / name)
    write_csv(output / "rwpe_across_graph_variance.csv", graph_variances)


def plot_landscape(rows, output):
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    fig.suptitle(f"Seed {rows[0]['seed']}, K={rows[0]['walk_length']}", fontsize=11)
    probes = (
        "relaxed_context",
        "relaxed_target",
        "missing_edge_absent",
        "missing_edge_present",
        "non_edge_absent",
        "non_edge_present",
    )
    for variant, name in LABELS.items():
        cohort = [r for r in rows if r["variant"] == variant]
        if not cohort:
            continue
        for metric, ax in zip(("average_precision", "bce"), axes[0], strict=True):
            points = [(numeric(r, metric), numeric(r, "energy")) for r in cohort]
            points = [(a, b) for a, b in points if a is not None and b is not None]
            if points:
                ax.scatter(*np.array(points).T, color=COLORS[variant], s=3, alpha=0.18, label=name)
            ax.set(xlabel=metric.replace("_", " ").capitalize(), ylabel="Numerical energy")
        interpolation = defaultdict(list)
        for row in cohort:
            if row["probe"] == "interpolation":
                interpolation[float(row["coordinate"])].append(float(row["energy"]))
        if interpolation:
            axes[1, 0].plot(
                sorted(interpolation),
                [np.mean(interpolation[a]) for a in sorted(interpolation)],
                color=COLORS[variant],
                label=name,
            )
        means = [
            np.mean(v) if (v := [float(r["energy"]) for r in cohort if r["probe"] == p]) else np.nan
            for p in probes
        ]
        axes[1, 1].plot(range(len(probes)), means, marker="o", color=COLORS[variant], label=name)
    axes[1, 0].set(xlabel="Interpolation toward target-aligned logits", ylabel="Mean energy")
    axes[1, 1].set(
        xticks=range(len(probes)),
        xticklabels=[p.replace("_", "\n") for p in probes],
        ylabel="Mean energy",
    )
    for ax in axes.flat:
        if ax.has_data():
            ax.legend(frameon=False, fontsize=7)
    save(fig, output / "energy_landscape")


def paired_comparisons(rows, train_budgets, output):
    """Match by run for budget change and by seed for baseline comparisons."""
    lookup = {(r["run"], r["step"]): r for r in rows}
    baseline = {(r["seed"], r["backend"], r["step"]): r for r in rows if r["variant"] == "none"}
    paired = []
    for row in rows:
        if row["requested_budget"] != "True" or row["variant"] == "direct":
            continue
        training = lookup[row["run"], train_budgets[row["run"]]]
        controls = (
            ("training_budget", training),
            ("original_ebt", baseline.get((row["seed"], row["backend"], row["step"]))),
        )
        for comparison, control in controls:
            if control is None:
                continue
            record = {k: row[k] for k in ("variant", "walk_length", "backend", "seed", "step")}
            record["comparison"] = comparison
            for metric in ("average_precision", "roc_auc", "bce"):
                a, b = numeric(row, metric), numeric(control, metric)
                record[f"delta_{metric}"] = a - b if a is not None and b is not None else None
            paired.append(record)
    write_csv(output / "paired_individual.csv", paired)
    write_csv(
        output / "paired_across_seeds.csv",
        aggregate(paired, ("variant", "walk_length", "backend", "step", "comparison")),
    )


def plot_cohort(paths, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    runs = load_runs(paths)
    if len({m["backend"] for _, m in runs}) > 1:
        raise ValueError("Plot one hardware backend at a time")
    rows, graphs, components, landscape, losses, datasets = [], [], [], [], [], []
    for path, meta in runs:
        identity = {k: meta[k] for k in ("variant", "walk_length", "seed", "backend")}
        identity["run"] = path.name
        for name, dest in (
            ("trajectory", rows),
            ("graphs", graphs),
            ("decomposition", components),
            ("landscape", landscape),
            ("dataset_graphs", datasets),
        ):
            dest.extend(identity | row for row in read_csv(path / f"{name}.csv"))
        logs = list(path.glob("lightning/version_*/metrics.csv"))
        if logs:
            losses.extend(
                identity | r for r in read_csv(max(logs, key=lambda p: p.stat().st_mtime))
            )
        graph_examples(path, meta, output)
    primary = ("variant", "walk_length", "backend")
    summary = aggregate(rows, (*primary, "step"))
    write_csv(output / "individual_runs.csv", rows)
    write_csv(output / "across_seeds.csv", summary)
    curve_grid(
        summary,
        {
            "average_precision": "Average precision",
            "roc_auc": "ROC-AUC",
            "bce": "BCE",
            "mean_energy": "Mean energy",
            "positive_favorable": "Favorable fraction, missing edges",
            "negative_favorable": "Favorable fraction, non-edges",
            "seconds_per_graph": "Inference seconds / graph",
            "peak_inference_bytes": "Peak allocated bytes",
        },
        output / "refinement",
    )
    curve_grid(
        aggregate(losses, (*primary, "epoch")),
        {"train_bce": "Training BCE", "val_bce": "Validation BCE"},
        output / "learning_curves",
        x="epoch",
        xlabel="Epoch",
    )

    # Average graph summaries within seed before combining runs.
    def graph_means(collection):
        seed_rows = aggregate(collection, (*primary, "step", "seed"))
        by_seed = {}
        for row in seed_rows:
            key = tuple(row[k] for k in (*primary, "step", "seed"))
            if key not in by_seed:
                by_seed[key] = dict(zip((*primary, "step", "seed"), key, strict=True))
            by_seed[key][row["metric"]] = row["mean"]
        return aggregate(list(by_seed.values()), (*primary, "step"))

    curve_grid(
        graph_means(components),
        {
            "direct_norm": "Direct gradient norm",
            "structural_norm": "Structural gradient norm",
            "total_norm": "Total gradient norm",
            "component_cosine": "Direct-structural cosine",
            "structural_direct_ratio": "Structural / direct norm",
            "component_sign_agreement": "Sign agreement",
            "correction_fraction": "Correction fraction",
            "worsening_fraction": "Worsening fraction",
        },
        output / "gradient_decomposition",
    )
    curve_grid(
        graph_means(graphs),
        {
            "candidate_node_variance": "Candidate RWPE node variance",
            "candidate_target_rmse": "Candidate-target RWPE RMSE",
            "context_node_variance": "Context RWPE node variance",
            "target_node_variance": "Target RWPE node variance",
        },
        output / "rwpe_evolution",
    )
    correlations(
        graphs,
        (
            ("energy", "average_precision"),
            ("energy", "bce"),
            ("candidate_target_rmse", "average_precision"),
            ("candidate_target_rmse", "bce"),
        ),
        output / "correlations.csv",
    )
    write_csv(output / "gradient_decomposition.csv", graph_means(components))
    distribution_plots(runs, output)
    seed, walk_length = example_cohort(runs)
    plot_landscape(
        [r for r in landscape if (r["seed"], r["walk_length"]) == (seed, walk_length)], output
    )
    costs = [meta for _, meta in runs]
    write_csv(output / "costs.csv", costs)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
    for ax, key in zip(
        axes, ("parameters", "training_seconds", "training_peak_bytes"), strict=True
    ):
        for row in aggregate(costs, primary):
            if row["metric"] == key:
                ax.barh(
                    f"{LABELS[row['variant']]} (K={row['walk_length']})",
                    row["mean"],
                    xerr=row["sd"],
                    color=COLORS[row["variant"]],
                )
        ax.set_xlabel(key.replace("_", " ").capitalize())
    save(fig, output / "costs")

    train_budgets = {
        path.name: str(
            yaml.safe_load((path / "config.yaml").read_text())["refinement"]["train_steps"]
        )
        for path, _ in runs
    }
    paired_comparisons(rows, train_budgets, output)
    ablation = [
        r
        for r in rows
        if r["variant"] in {"context", "candidate"} and r["step"] == train_budgets[r["run"]]
    ]
    ablation = aggregate(ablation, primary)
    write_csv(output / "walk_length_ablation.csv", ablation)
    curve_grid(
        [dict(r, k=r["walk_length"], walk_length=None) for r in ablation],
        {"average_precision": "Average precision", "bce": "BCE"},
        output / "walk_length_ablation",
        x="k",
        xlabel="Walk length",
    )

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    first = datasets[0]["run"]
    for ax, key in zip(axes, ("nodes", "bonds"), strict=True):
        for split in ("train", "val", "test"):
            data = [int(r[key]) for r in datasets if r["run"] == first and r["split"] == split]
            ax.hist(
                data, bins=np.arange(min(data), max(data) + 2) - 0.5, histtype="step", label=split
            )
        ax.set(xlabel=key.capitalize(), ylabel="Molecules")
        ax.legend(frameon=False)
    save(fig, output / "dataset")


def plot_completion(paths, output):
    """Plot seed means and sample SD for completion and descent metrics."""
    metrics = {
        "mrr": "MRR per molecule",
        "hits_at_1": "Hits@1 per molecule",
        "exact_match": "Exact match",
        "errors": "Mean bond errors",
        "task_loss": "Mean task loss",
        "energy_decrease_fraction": "Fraction with lower energy",
        "gradient_task_cosine": "Update gradient / task gradient cosine",
        "structural_task_cosine": "RWPE gradient / task gradient cosine",
        "fewer_errors_given_energy_decrease": "Fewer errors given energy decrease",
        "same_errors_given_energy_decrease": "Equal errors given energy decrease",
        "more_errors_given_energy_decrease": "More errors given energy decrease",
    }
    runs = load_runs(paths)
    if len({(meta.get("typed", False), meta["backend"]) for _, meta in runs}) != 1:
        raise ValueError("Compare one bond representation and hardware backend at a time")
    rows = []
    for path, meta in runs:
        identity = {k: meta[k] for k in ("variant", "walk_length", "seed", "backend")}
        rows.extend(identity | row for row in read_csv(path / "completion.csv"))
    write_csv(output / "completion_runs.csv", rows)
    summary = aggregate(rows, ("variant", "walk_length", "backend", "step"))
    write_csv(output / "completion_across_seeds.csv", summary)
    curve_grid(summary, metrics, output / "completion")


def plot_ranking_sweep(paths, output):
    """Report each loss weight independently and compare paired seeds."""
    summaries = []
    for path, meta in load_runs(paths):
        rows = read_csv(path / "completion.csv")
        probe_rows = read_csv(path / "energy_ranking.csv")
        identity = {
            key: meta[key]
            for key in ("variant", "seed", "backend", "walk_length", "split", "ranking_weight")
        }
        for row in rows:
            probes = {
                f"{probe['edit']}_energy_order": probe["correct_order_fraction"]
                for probe in probe_rows
                if probe["step"] == row["step"]
            }
            summaries.append(identity | row | probes)
    write_csv(output / "ranking_runs.csv", summaries)
    keys = ("split", "backend", "variant", "walk_length", "ranking_weight", "step")
    summary = aggregate(summaries, keys)
    write_csv(output / "ranking_across_seeds.csv", summary)
    for weight in sorted({row["ranking_weight"] for row in summaries}):
        rows = [row for row in summary if row["ranking_weight"] == weight]
        curve_grid(
            rows,
            {
                "task_loss": "Cross-entropy",
                "mrr": "MRR per molecule",
                "exact_match": "Typed exact match",
                "connectivity_energy_order": "Correct energy order, connectivity",
                "bond_type_energy_order": "Correct energy order, type",
                "fewer_errors_given_energy_decrease": "Fewer errors given lower energy",
            },
            output / f"ranking-{weight!r}" / "completion",
        )

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    metrics = {
        "task_loss": "Cross-entropy",
        "connectivity_energy_order": "Correct energy order, connectivity",
        "bond_type_energy_order": "Correct energy order, type",
    }
    for ax, (metric, label) in zip(axes, metrics.items(), strict=True):
        for variant in LABELS:
            rows = [
                row
                for row in summary
                if row["metric"] == metric and row["variant"] == variant and row["step"] == "3"
            ]
            for k in sorted({row["walk_length"] for row in rows}):
                points = [row for row in rows if row["walk_length"] == k]
                ax.errorbar(
                    [row["ranking_weight"] for row in points],
                    [row["mean"] for row in points],
                    yerr=[row["sd"] or 0 for row in points],
                    color=COLORS[variant],
                    label=f"{LABELS[variant]} K={k}",
                    marker="o",
                    capsize=3,
                )
        ax.set(xlabel="Ranking loss weight", ylabel=label)
        ax.grid(alpha=0.2)
        if ax.has_data():
            ax.legend(frameon=False, fontsize=8)
    save(fig, output / "ranking_comparison")
