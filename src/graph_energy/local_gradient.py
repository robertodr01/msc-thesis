"""Measure whether local energy descent increases bond existence."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from graph_energy.bond_metrics import categorical_metrics
from graph_energy.metrics import link_metrics
from graph_energy.probe_io import load_probe, valid_probe_args, write_probe_csv
from graph_energy.refinement import refine


def descent_signals(module, z, gradient, alpha):
    """Directional derivative of the existence logit and its finite update."""
    before = module.binary_scores(z)
    after = module.binary_scores(z - alpha * gradient)
    if module.categorical:
        weights = z[..., 1:].softmax(-1)
        slope = gradient[..., 0] - (gradient[..., 1:] * weights).sum(-1)
    else:
        slope = -gradient
    return slope, after - before, before.sigmoid()


def collect(rows, z, gradient, module, decoder, labels, first, source, value):
    alpha = module.config["refinement"]["step_size"]
    slope, change, probability = descent_signals(module, z, gradient, alpha)
    for index in range(len(z)):
        valid = decoder.mask[index]
        packed = torch.stack((labels[index], slope[index], change[index], probability[index]), -1)
        for label, direction, update, confidence in packed[valid].cpu().tolist():
            rows.append(
                {
                    "graph": first + index,
                    "source": source,
                    "value": value,
                    "true_edge": bool(label),
                    "existence_slope": direction,
                    "existence_logit_update": update,
                    "before_probability": confidence,
                }
            )


def summarize(rows, tolerance):
    per_graph = {}
    for row in rows:
        key = (row["source"], row["value"], row["true_edge"], row["graph"])
        per_graph.setdefault(key, []).append(row)
    groups = {}
    for (source, value, true, _), items in per_graph.items():
        slope = np.array([row["existence_slope"] for row in items])
        update = np.array([row["existence_logit_update"] for row in items])
        metrics = (
            (slope > tolerance).mean(),
            (slope < -tolerance).mean(),
            (abs(slope) <= tolerance).mean(),
            (update > tolerance).mean(),
            slope.mean(),
            update.mean(),
            np.mean([r["before_probability"] for r in items]),
        )
        groups.setdefault((source, value, true), []).append(metrics)
    fields = (
        "slope_positive",
        "slope_negative",
        "slope_near_zero",
        "update_positive",
        "mean_slope",
        "mean_logit_update",
        "mean_probability",
    )
    return [
        {
            "source": source,
            "value": value,
            "true_edge": true,
            "graphs": len(values),
            **dict(zip(fields, np.mean(values, axis=0).tolist(), strict=True)),
        }
        for (source, value, true), values in sorted(groups.items())
    ]


def measure(module, data, manager, limit, margins, steps):
    generator = torch.Generator().manual_seed(module.config["seed"] + 1)
    alpha = module.config["refinement"]["step_size"]
    rows = []
    predictions = {step: [] for step in steps}
    first = 0
    for batch in data.val_dataloader():
        size = min(len(batch["x"]), limit - first)
        x, context, nodes, target = manager.move(
            tuple(batch[key][:size] for key in ("x", "context", "nodes", "target"))
        )
        observed = manager.move(batch["context_bonds"][:size]) if module.typed else None
        decoder = module.decoder(context, nodes, observed)
        energy = module.energy(observed)
        labels = target[:, decoder.i, decoder.j]
        classes = (
            manager.move(batch["target_bonds"][:size])[:, decoder.i, decoder.j]
            if module.categorical
            else labels
        )
        initial = decoder.initialize(module.config["refinement"]["init_std"], generator)
        _, trajectory = refine(
            energy,
            x,
            context,
            nodes,
            max(steps),
            alpha,
            initial=initial,
            capture=steps,
            decoder=decoder,
        )
        for step, (z, _, _, _, grad) in trajectory.items():
            collect(rows, z, grad, module, decoder, labels, first, "rollout", step)
            predictions[step].append(
                (
                    z.cpu().numpy(),
                    module.binary_scores(z).cpu().numpy(),
                    labels.cpu().numpy(),
                    classes.cpu().numpy(),
                    decoder.mask.cpu().numpy(),
                )
            )
        for margin in margins:
            if module.categorical:
                z = torch.zeros_like(initial)
                z[..., 0] = margin
            else:
                z = torch.full_like(initial, -margin)
            z.requires_grad_(True)
            grad = torch.autograd.grad(energy(x, context, decoder.adjacency(z), nodes).sum(), z)[0]
            collect(rows, z.detach(), grad, module, decoder, labels, first, "context", margin)
        first += size
        if first >= limit:
            break
    quality = []
    for step, batches in predictions.items():
        z, binary, target, classes, mask = (
            np.concatenate(items) for items in zip(*batches, strict=True)
        )
        metrics = link_metrics(binary, target, mask)
        result = {
            key: metrics[key]
            for key in ("average_precision", "bce", "recall", "context_identical_percent")
        }
        if module.categorical:
            category = categorical_metrics(z, classes, mask)
            result.update(
                {
                    key: category[key]
                    for key in (
                        "categorical_ce",
                        "categorical_accuracy",
                        "missing_bond_type_accuracy",
                    )
                }
            )
        quality.append({"step": step, **result})
    return rows, first, quality


def plot(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, source in zip(axes, ("context", "rollout"), strict=True):
        for true, label in ((True, "True missing"), (False, "Nonedge")):
            points = [r for r in summary if r["source"] == source and r["true_edge"] == true]
            ax.plot(
                [p["value"] for p in points],
                [100 * p["slope_positive"] for p in points],
                marker="o",
                label=label,
            )
        ax.set(
            xlabel="Context margin" if source == "context" else "Refinement step",
            ylabel="Existence increases under descent (%)",
            ylim=(-2, 102),
        )
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "gradient_signs.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", default="cpu")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--margins", nargs="+", type=float, default=[1, 2, 4, 8])
    parser.add_argument("--steps", nargs="+", type=int, default=[0, 1, 2, 3, 8, 32])
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument(
        "--initialization",
        choices=("checkpoint", "gaussian", "training_prior"),
        default="checkpoint",
    )
    args = parser.parse_args()
    if min(args.steps) < 0 or not valid_probe_args(args.limit, args.margins, args.tolerance):
        parser.error("Invalid graph limit, margins, steps or tolerance")
    try:
        module, data, manager = load_probe(args.checkpoint, args.accelerator)
    except ValueError as error:
        parser.error(str(error))
    if args.initialization == "gaussian":
        module.prior = None
    elif args.initialization == "training_prior":
        prior = module.config["refinement"].get("class_prior")
        if not module.categorical or prior is None:
            parser.error(
                "Training-prior override requires a categorical checkpoint with a saved prior"
            )
        module.prior = prior
    rows, graphs, quality = measure(
        module, data, manager, args.limit, sorted(set(args.margins)), sorted(set(args.steps))
    )
    if not rows or not all(
        np.isfinite(r["existence_slope"]) and np.isfinite(r["existence_logit_update"]) for r in rows
    ):
        raise ValueError("No finite editable-pair measurements")
    summary = summarize(rows, args.tolerance)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, records in (("pairs", rows), ("summary", summary), ("quality", quality)):
        write_probe_csv(args.output / f"{name}.csv", records)
    (args.output / "metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "split": "validation",
                "graphs": graphs,
                "seed": module.config["seed"],
                "tolerance": args.tolerance,
                "hardware": manager.metadata(),
                "alpha": module.config["refinement"]["step_size"],
                "initialization": args.initialization,
                "active_prior": module.prior,
            },
            indent=2,
        )
    )
    plot(summary, args.output)


if __name__ == "__main__":
    main()
