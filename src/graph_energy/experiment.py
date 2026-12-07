"""Reproduce an experiment from YAML or evaluate an existing checkpoint."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import lightning.pytorch as pl
import numpy as np
import torch
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from sklearn.metrics import precision_recall_curve

from graph_energy.data import MolecularDataModule
from graph_energy.landscape import energy_anchors
from graph_energy.lightning_module import LinkPrediction
from graph_energy.metrics import link_metrics
from graph_energy.models.selection import VARIANTS, model_options
from graph_energy.plots import plot_examples, plot_metrics
from graph_energy.profiling import FitProfile, profile_inference
from graph_energy.refinement import Candidate, refine
from graph_energy.utils.device import DeviceManager


@torch.no_grad()
def validation_threshold(module, data, manager):
    """Choose one F1 threshold at K_train, then freeze it across test budgets."""
    generator = torch.Generator().manual_seed(module.config["seed"] + 1)
    scores, labels = [], []
    for batch in data.val_dataloader():
        x, context, nodes = manager.move(tuple(batch[k] for k in ("x", "context", "nodes")))
        candidate = Candidate(context, nodes)
        initial = candidate.initialize(module.config["refinement"]["init_std"], generator)
        z = module.predict_edges(x, context, nodes, initial=initial)
        target = manager.move(batch["target"])[:, candidate.i, candidate.j]
        scores.append(z[candidate.mask].cpu().numpy())
        labels.append(target[candidate.mask].cpu().numpy())
    y = np.concatenate(labels)
    if np.unique(y).size < 2:
        return 0.0
    p, r, thresholds = precision_recall_curve(y, np.concatenate(scores))
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thresholds[f1.argmax()])


def evaluate(module, data, manager, output, *, validation=False):
    module = manager.move(module).eval().requires_grad_(False)
    config = module.config
    settings = config["refinement"]
    threshold = validation_threshold(module, data, manager)
    calibration_step = settings["train_steps"] if module.kind == "ebt" else 0
    (output / "threshold.json").write_text(
        json.dumps(
            {
                "validation_logit_threshold": threshold,
                "calibration_step": calibration_step,
            },
            indent=2,
        )
    )
    budgets = (
        sorted(set(settings["inference_steps"]) | {settings["train_steps"]})
        if module.kind == "ebt"
        else [0]
    )
    samples = {step: [] for step in range(max(budgets) + 1)}
    generator = torch.Generator().manual_seed(config["seed"] + (1 if validation else 2))
    examples = []
    anchors = []
    offset = 0
    loader = data.val_dataloader() if validation else data.test_dataloader()
    profiling = config.get("profiling", {})
    if profiling.get("enabled", False):
        profile = profile_inference(
            module, loader, manager, budgets, profiling.get("track_memory", True)
        )
        (output / "inference_profile.json").write_text(json.dumps({"budgets": profile}, indent=2))
    for batch in loader:
        x, context, nodes = manager.move(tuple(batch[k] for k in ("x", "context", "nodes")))
        candidate = Candidate(context, nodes)
        if module.kind == "ebt":
            initial = candidate.initialize(settings["init_std"], generator)
            maximum = max(budgets)
            _, trajectory = refine(
                module.model,
                x,
                context,
                nodes,
                maximum,
                settings["step_size"],
                initial=initial,
                capture=range(maximum + 1),
                synchronize=manager.synchronize,
            )
        else:
            manager.synchronize()
            start = perf_counter()
            with torch.no_grad():
                z = module.predict_edges(x, context, nodes)
            manager.synchronize()
            trajectory = {0: (z, None, None, perf_counter() - start, None)}
        target_tensor = manager.move(batch["target"])[:, candidate.i, candidate.j]
        if module.kind == "ebt" and not validation:
            records = energy_anchors(
                module.model, x, context, nodes, candidate, target_tensor, trajectory
            )
            for record in records:
                record["graph"] += offset
            anchors.extend(records)
            offset += len(x)
        target = target_tensor.cpu().numpy()
        mask = candidate.mask.cpu().numpy()
        for step in samples:
            z, energy, norm, elapsed, grad = trajectory[step]
            previous = trajectory[step - 1][1] if step else None
            decreases = (energy < previous) if previous is not None else None
            samples[step].append(
                (
                    z.cpu().numpy(),
                    target,
                    mask,
                    energy.cpu().numpy() if energy is not None else None,
                    norm.cpu().numpy() if norm is not None else None,
                    decreases.cpu().numpy() if decreases is not None else None,
                    elapsed,
                    grad.cpu().numpy() if grad is not None else None,
                    trajectory[step - 1][0].cpu().numpy() if step else None,
                )
            )
        if not examples:
            for index in range(min(3, len(x))):
                examples.append(
                    (
                        batch["target"][index].numpy(),
                        batch["context"][index].numpy(),
                        x[index, nodes[index]].argmax(-1).cpu().tolist(),
                        {
                            step: candidate.adjacency(trajectory[step][0])[index].cpu().numpy()
                            for step in trajectory
                        },
                    )
                )
    rows = []
    for step, values in samples.items():
        logits, targets, masks, energy, norm, decreases, elapsed, grads, previous_logits = zip(
            *values, strict=True
        )
        row = link_metrics(
            *(np.concatenate(array) for array in (logits, targets, masks)),
            threshold=threshold,
        )
        if grads[0] is not None:
            gradient = np.concatenate(grads)
            labels, valid = np.concatenate(targets), np.concatenate(masks)
            current = np.concatenate(logits)[valid]
            row["near_zero_gradient_fraction"] = float(np.mean(np.abs(gradient[valid]) < 1e-6))
            row["mean_abs_update"] = row["max_abs_update"] = row["binary_change_fraction"] = None
            if previous_logits[0] is not None:
                previous = np.concatenate(previous_logits)[valid]
                row["mean_abs_update"] = float(np.mean(np.abs(current - previous)))
                row["max_abs_update"] = float(np.max(np.abs(current - previous)))
                row["binary_change_fraction"] = float(np.mean((current >= 0) != (previous >= 0)))
            for label, name in ((1, "positive"), (0, "negative")):
                group = gradient[valid & (labels == label)]
                average = float(group.mean()) if group.size else None
                row[f"{name}_energy_gradient"] = average
                row[f"{name}_desired_gradient_fraction"] = (
                    float(np.mean(group < 0 if label else group > 0)) if group.size else None
                )
                row[f"{name}_logit_update"] = (
                    -settings["step_size"] * average
                    if average is not None and step < max(budgets)
                    else None
                )
        row.update(
            kind=module.kind,
            step=step,
            requested_budget=step in budgets,
            mean_energy=float(np.mean(np.concatenate(energy))) if energy[0] is not None else None,
            gradient_norm=float(np.mean(np.concatenate(norm))) if norm[0] is not None else None,
            energy_decrease_fraction=(
                float(np.mean(np.concatenate(decreases))) if decreases[0] is not None else None
            ),
            seconds_per_graph=sum(elapsed) / sum(len(batch) for batch in logits),
        )
        rows.append(row)
    initial_energy = rows[0]["mean_energy"]
    for row in rows:
        row["energy_change"] = (
            row["mean_energy"] - initial_energy if initial_energy is not None else None
        )
    filename = "validation_trajectory.csv" if validation else "trajectory.csv"
    with (output / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if anchors:
        with (output / "energy_reference.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(anchors[0]))
            writer.writeheader()
            writer.writerows(anchors)
        ordering = {}
        for scale in (1, 2, 4, 8):
            groups = {
                name: np.array(
                    [r["energy"] for r in anchors if r["scale"] == scale and r["candidate"] == name]
                )
                for name in (
                    "target",
                    "context",
                    "incorrect",
                    "partial",
                    "excessive",
                    "refined_binary",
                )
            }
            ordering[scale] = {
                name: float(np.mean(groups["target"] < values))
                for name, values in groups.items()
                if name != "target"
            }
        (output / "energy_ordering.json").write_text(json.dumps(ordering, indent=2))
    if not validation:
        plot_metrics(rows, output)
        plot_examples(examples, output, overview_steps=budgets)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate", "plot"))
    parser.add_argument("--config", type=Path, default=Path("configs/qm9_link_prediction.yaml"))
    parser.add_argument("--kind", choices=("ebt", "baseline"), default="ebt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline-results", type=Path)
    parser.add_argument("--inference-steps", type=int, nargs="+")
    parser.add_argument("--step-size", type=float)
    parser.add_argument("--train-steps", type=int)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--smoke", action="store_true", help="Train on 40 molecules for one epoch")
    parser.add_argument("--accelerator", choices=("cpu", "mps", "cuda", "auto"))
    args = parser.parse_args()
    if args.command == "plot":
        plot_metrics(None, args.output, args.baseline_results)
        return
    if args.command == "evaluate" and args.checkpoint is None:
        parser.error("evaluate requires --checkpoint")
    if args.command != "train" and (args.train_steps is not None or args.variant is not None):
        parser.error("--train-steps and --variant apply only to new training")
    if args.command == "train":
        config = yaml.safe_load(args.config.read_text())
        if args.variant:
            config["model"].update(model_options(args.variant))
        if args.kind == "baseline":
            config["model"].pop("global_energy", None)
        if args.train_steps is not None:
            config["refinement"]["train_steps"] = args.train_steps
        if args.smoke:
            config["data"].update(max_samples=40, batch_size=8, num_workers=0)
            config["model"].update(hidden_dim=16, num_layers=1)
            config["training"]["max_epochs"] = 1
        pl.seed_everything(config["seed"], workers=True)
        if args.max_samples is not None:
            config["data"]["max_samples"] = args.max_samples
        if args.num_workers is not None:
            config["data"]["num_workers"] = args.num_workers
        if args.epochs is not None:
            config["training"]["max_epochs"] = args.epochs
    else:
        module = LinkPrediction.load_from_checkpoint(args.checkpoint, map_location="cpu")
        config = module.config
        pl.seed_everything(config["seed"], workers=True)
    settings = config["training"]
    if args.profile:
        config.setdefault("profiling", {})["enabled"] = True
    refine_cfg = config["refinement"]
    if args.inference_steps is not None:
        refine_cfg["inference_steps"] = args.inference_steps
    if args.step_size is not None:
        refine_cfg["step_size"] = args.step_size
    if (
        refine_cfg["train_steps"] < 1
        or not refine_cfg["inference_steps"]
        or min(refine_cfg["inference_steps"]) < 0
        or not isfinite(refine_cfg["step_size"])
        or refine_cfg["step_size"] <= 0
        or refine_cfg["init_std"] <= 0
    ):
        parser.error("invalid refinement budget, step size or initialization scale")
    if settings["devices"] != 1 or str(settings["precision"]) not in ("32", "32-true"):
        parser.error("the prototype supports one device in FP32")
    manager = DeviceManager({"accelerator": args.accelerator or settings["accelerator"]})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.yaml").write_text(yaml.safe_dump(config))
    (args.output / "hardware.json").write_text(json.dumps(manager.metadata(), indent=2))
    data = MolecularDataModule(config["data"], config["seed"])
    data.setup()
    counts = {name: split.class_counts() for name, split in data.splits.items()}
    (args.output / "class_counts.json").write_text(json.dumps(counts, indent=2))
    if args.command == "train":
        module = LinkPrediction(config, args.kind)
    (args.output / "splits.json").write_text(
        json.dumps({name: len(split) for name, split in data.splits.items()}, indent=2)
    )
    options = config["model"]
    model_info = {
        "trainable_parameters": sum(p.numel() for p in module.parameters() if p.requires_grad),
        "kind": module.kind,
        "layers": options.get("num_layers", 2),
        "hidden_dim": options.get("hidden_dim", 64),
        "edge_hidden_dim": options.get("edge_hidden_dim", 32)
        if options.get("encoder", "original") != "original"
        else 2,
        "global_hidden_dim": options.get("global_hidden_dim", 32)
        if options.get("encoder", "original") != "original"
        else None,
        "heads": options.get("num_heads", 4),
    }
    (args.output / "model.json").write_text(json.dumps(model_info, indent=2))
    if args.command == "train":
        best = ModelCheckpoint(
            dirpath=args.output / "checkpoints", filename="best", monitor="val_ap", mode="max"
        )
        profile_config = config.get("profiling", {})
        profiler = (
            FitProfile(manager, profile_config.get("track_memory", True))
            if profile_config.get("enabled", False)
            else None
        )
        trainer = pl.Trainer(
            accelerator=manager.accelerator,
            devices=1,
            precision="32-true",
            inference_mode=False,
            max_epochs=settings["max_epochs"],
            gradient_clip_val=settings["gradient_clip_val"],
            logger=CSVLogger(args.output, name="lightning"),
            callbacks=[best, profiler] if profiler else [best],
        )
        manager.synchronize()
        started = perf_counter()
        trainer.fit(module, datamodule=data)
        manager.synchronize()
        if profiler:
            info = profiler.summary(
                trainer,
                refine_cfg["train_steps"] if args.kind == "ebt" else 0,
                perf_counter() - started,
            )
            (args.output / "training_profile.json").write_text(json.dumps(info, indent=2))
        checkpoint = args.output / "selected.ckpt"
        copyfile(best.best_model_path, checkpoint)
        module = LinkPrediction.load_from_checkpoint(checkpoint, map_location="cpu")
    rows = evaluate(module, data, manager, args.output, validation=args.validation_only)
    print(
        json.dumps(
            [
                {key: row[key] for key in ("step", "average_precision", "bce")}
                for row in rows
                if row["requested_budget"]
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
