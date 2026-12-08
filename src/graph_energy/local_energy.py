"""Offline one-pair perturbations of the relaxed observed context."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from graph_energy.probe_io import load_probe, valid_probe_args, write_probe_csv


def matched_summary(groups, tolerance):
    """Average comparisons within a molecule and observed positive bond type."""
    per_graph = {}
    for (graph, _), (positive, negative) in groups.items():
        if not positive or not negative:
            continue
        p, n = np.asarray(positive), np.asarray(negative)
        difference = p[:, None] - n[None, :]
        stats = [
            p.mean(),
            n.mean(),
            (p < -tolerance).mean(),
            (n < -tolerance).mean(),
            (p > tolerance).mean(),
            (n > tolerance).mean(),
            (difference < -tolerance).mean() + 0.5 * (abs(difference) <= tolerance).mean(),
            p.mean() - n.mean(),
        ]
        per_graph.setdefault(graph, []).append(stats)
    keys = (
        "true_mean_delta",
        "false_mean_delta",
        "true_decreases",
        "false_decreases",
        "true_increases",
        "false_increases",
        "matched_ranking",
        "true_minus_false",
    )
    if not per_graph:
        return {"graphs": 0, **dict.fromkeys(keys)}
    graph_values = np.array([np.mean(values, axis=0) for values in per_graph.values()])
    return {
        "graphs": len(per_graph),
        **dict(zip(keys, graph_values.mean(axis=0).tolist(), strict=True)),
    }


@torch.no_grad()
def probe(module, loader, manager, margins, limit):
    rows = []
    graph = 0
    for batch in loader:
        x, context, nodes, binary = manager.move(
            tuple(batch[key] for key in ("x", "context", "nodes", "target"))
        )
        observed = manager.move(batch["context_bonds"]) if module.typed else None
        typed = manager.move(batch["target_bonds"]) if module.categorical else None
        for index in range(min(len(x), limit - graph)):
            select = slice(index, index + 1)
            c, n, features = context[select], nodes[select], x[select]
            seen = observed[select] if observed is not None else None
            decoder = module.decoder(c, n, seen)
            i, j = decoder.i, decoder.j
            labels = (typed if typed is not None else binary)[index, i, j].long()
            editable = decoder.mask[0].nonzero().flatten()
            classes = sorted(set(labels[editable].cpu().tolist()) - {0})
            for category in classes:
                pairs = editable[(labels[editable] == category) | (labels[editable] == 0)]
                pairs = pairs.cpu().tolist()
                if not pairs:
                    continue
                count = len(pairs) + 1
                args = (
                    features.expand(count, -1, -1),
                    c.expand(count, -1, -1),
                    n.expand(count, -1),
                )
                known = seen.expand(count, -1, -1) if seen is not None else None
                expanded = module.decoder(args[1], args[2], known)
                action = torch.tensor(pairs, device=c.device)
                row_ids = torch.arange(1, count, device=c.device)
                for margin in margins:
                    if typed is None:
                        logits = c.new_full((count, len(i)), -margin)
                        logits[row_ids, action] = margin
                    else:
                        logits = c.new_zeros((count, len(i), module.classes))
                        logits[..., 0] = margin
                        logits[row_ids, action, 0] = 0
                        logits[row_ids, action, category] = margin
                    energy = module.energy(known)(
                        args[0], args[1], expanded.adjacency(logits), args[2]
                    )
                    delta = (energy[1:] - energy[:1]).cpu().tolist()
                    if not np.isfinite(delta).all():
                        raise FloatingPointError(f"Nonfinite local energy at graph {graph}")
                    endpoints = list(
                        zip(i[action].cpu().tolist(), j[action].cpu().tolist(), strict=True)
                    )
                    truth = labels[action].cpu().tolist()
                    for (left, right), target, value in zip(endpoints, truth, delta, strict=True):
                        rows.append(
                            {
                                "graph": graph,
                                "margin": margin,
                                "i": left,
                                "j": right,
                                "probe_class": category,
                                "true_edge": target == category,
                                "delta_energy": value,
                            }
                        )
            graph += 1
        if graph >= limit:
            break
    return rows, graph


def plot(rows, output):
    margins = sorted({row["margin"] for row in rows})
    fig, axes = plt.subplots(1, len(margins), figsize=(4 * len(margins), 3.5), squeeze=False)
    for ax, margin in zip(axes[0], margins, strict=True):
        for true, label in ((True, "True missing"), (False, "Nonedge")):
            deltas = [
                r["delta_energy"] for r in rows if r["margin"] == margin and r["true_edge"] == true
            ]
            if deltas:
                ax.hist(deltas, bins=30, density=True, histtype="step", label=label)
        ax.axvline(0, color="gray", linestyle="--")
        ax.set(title=f"Margin {margin:g}", xlabel="Added-bond energy minus context energy")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "local_energy.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--margins", nargs="+", type=float, default=[1, 2, 4, 8])
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    if not valid_probe_args(args.limit, args.margins, args.tolerance):
        parser.error("Use positive margins, a positive graph limit and a nonnegative tolerance")
    try:
        module, data, manager = load_probe(args.checkpoint, args.accelerator)
    except ValueError as error:
        parser.error(str(error))
    margins = sorted(set(args.margins))
    rows, graphs = probe(module, data.val_dataloader(), manager, margins, args.limit)
    if not rows:
        raise ValueError("No validation graph contains a missing bond")
    args.output.mkdir(parents=True, exist_ok=False)
    write_probe_csv(args.output / "local_energy.csv", rows)
    summary = {}
    for margin in margins:
        groups = {}
        for row in rows:
            if row["margin"] == margin:
                key = (row["graph"], row["probe_class"])
                groups.setdefault(key, ([], []))[not row["true_edge"]].append(row["delta_energy"])
        summary[margin] = matched_summary(groups, args.tolerance)
    report = {
        "checkpoint": str(args.checkpoint),
        "dataset": module.config["data"]["dataset"],
        "split": "validation",
        "seed": module.config["seed"],
        "graphs_evaluated": graphs,
        "categorical": module.categorical,
        "sign_tolerance": args.tolerance,
        "hardware": manager.metadata(),
        "margins": summary,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2))
    plot(rows, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
