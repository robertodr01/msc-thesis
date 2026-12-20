"""Reevaluate a trained checkpoint using the unchanged inference algorithm."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from graph_ebt_gm.evaluation import evaluate, write_csv
from graph_ebt_gm.landscape import run_landscape
from graph_ebt_gm.model import GradientMatchingEBT
from graph_energy.data import MolecularDataModule
from graph_energy.utils.device import DeviceManager


def rankdata(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = np.cumsum(counts) - (counts - 1) / 2
    return ranks[inverse]


def energy_relationship(path):
    groups = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            groups[int(row["graph"])].append(row)
    summary = []
    for metric, improvement in (("ap", 1), ("bce", -1)):
        correlations = defaultdict(list)
        counts = defaultdict(int)
        for group in groups.values():
            valid = [row for row in group if row[metric] and row["energy"]]
            if len(valid) < 2:
                continue
            e = np.array([float(row["energy"]) for row in valid])
            q = np.array([float(row[metric]) for row in valid])
            de, dq = np.diff(e), np.diff(q)
            decreasing = de < -1e-6
            counts["energy_decreases"] += int(decreasing.sum())
            counts["quality_improves"] += int((decreasing & (improvement * dq > 1e-6)).sum())
            counts["quality_worsens"] += int((decreasing & (improvement * dq < -1e-6)).sum())
            for key, x, y in (
                ("pearson", e, q),
                ("spearman", rankdata(e), rankdata(q)),
                ("delta_pearson", de, dq),
                ("delta_spearman", rankdata(de), rankdata(dq)),
            ):
                if len(x) > 1 and np.ptp(x) and np.ptp(y):
                    correlations[key].append(float(np.corrcoef(x, y)[0, 1]))
        summary.append(
            {
                "metric": metric,
                **{
                    k: np.mean(correlations[k]).item() if correlations[k] else None
                    for k in ("pearson", "spearman", "delta_pearson", "delta_spearman")
                },
                "energy_decreases": counts["energy_decreases"],
                "improving_fraction": counts["quality_improves"] / counts["energy_decreases"]
                if counts["energy_decreases"]
                else None,
                "worsening_fraction": counts["quality_worsens"] / counts["energy_decreases"]
                if counts["energy_decreases"]
                else None,
            }
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument(
        "--initialization", choices=("prior", "gaussian", "perturbed_prior"), default="prior"
    )
    parser.add_argument("--perturb-std", type=float, default=0.25)
    parser.add_argument("--step-size", type=float)
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--landscape", action="store_true")
    parser.add_argument(
        "--quadratic",
        action="store_true",
        help="Use a direct checkpoint as the center of a quadratic energy",
    )
    parser.add_argument(
        "--frozen-budget",
        type=int,
        help="Evaluate only this preselected budget on test instead of validation",
    )
    args = parser.parse_args()
    if args.frozen_budget is not None and (
        args.landscape or args.steps or args.step_size is not None or args.initialization != "prior"
    ):
        parser.error("Use the recorded validation budget and original inference settings for test")
    model = GradientMatchingEBT.load_from_checkpoint(args.checkpoint, map_location="cpu")
    if args.quadratic and (model.kind != "baseline" or args.landscape):
        parser.error(
            "--quadratic requires a direct checkpoint and omits learned landscape sections"
        )
    device = DeviceManager({"accelerator": args.accelerator})
    config = model.config
    data = MolecularDataModule(config["data"], config["seed"])
    data.setup()
    test = args.frozen_budget is not None
    steps = (
        [args.frozen_budget] if test else (args.steps or config["refinement"]["inference_steps"])
    )
    args.output.mkdir(parents=True, exist_ok=False)
    evaluate(
        model,
        data.test_dataloader() if test else data.val_dataloader(),
        device,
        args.output,
        steps,
        seed=config["seed"] + (2 if test else 1),
        strategy=args.initialization,
        alpha=args.step_size,
        perturb_std=args.perturb_std,
        quadratic=args.quadratic,
    )
    if args.landscape:
        run_landscape(model, device, args.output)
    if not test:
        write_csv(
            args.output / "energy_relationship.csv",
            energy_relationship(args.output / "graph_trajectories.csv"),
        )
    (args.output / "diagnostic_config.json").write_text(
        json.dumps(
            {
                "split": "test" if test else "validation",
                "checkpoint": str(args.checkpoint),
                "steps": steps,
                "initialization": args.initialization,
                "perturb_std": args.perturb_std,
                "step_size": args.step_size,
                "quadratic": args.quadratic,
                "backend": device.metadata(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
