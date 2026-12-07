"""Reproduce an experiment from YAML or evaluate an existing checkpoint."""

import argparse
import csv
import json
import subprocess
from math import isfinite
from pathlib import Path
from shutil import copyfile, which
from time import perf_counter

import lightning.pytorch as pl
import numpy as np
import torch
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from sklearn.metrics import precision_recall_curve

from graph_energy.bond_metrics import categorical_metrics
from graph_energy.bond_plots import plot_bond_panels
from graph_energy.data import BOND_CLASSES, MolecularDataModule, removal_count
from graph_energy.landscape import categorical_anchors, energy_anchors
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
        observed = manager.move(batch["context_bonds"]) if module.typed else None
        candidate = module.decoder(context, nodes, observed)
        initial = candidate.initialize(module.config["refinement"]["init_std"], generator)
        z = module.binary_scores(
            module.predict_edges(x, context, nodes, observed=observed, initial=initial)
        )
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
    categorical_batches = {step: [] for step in samples}
    category_details = {}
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
        observed = manager.move(batch["context_bonds"]) if module.typed else None
        candidate = module.decoder(context, nodes, observed)
        if module.kind == "ebt":
            initial = candidate.initialize(settings["init_std"], generator)
            maximum = max(budgets)
            _, trajectory = refine(
                module.energy(observed),
                x,
                context,
                nodes,
                maximum,
                settings["step_size"],
                initial=initial,
                capture=range(maximum + 1),
                synchronize=manager.synchronize,
                decoder=candidate,
            )
        else:
            manager.synchronize()
            start = perf_counter()
            with torch.no_grad():
                z = module.predict_edges(x, context, nodes, observed=observed)
            manager.synchronize()
            trajectory = {0: (z, None, None, perf_counter() - start, None)}
        target_tensor = manager.move(batch["target"])[:, candidate.i, candidate.j]
        classes = (
            manager.move(batch["target_bonds"])[:, candidate.i, candidate.j]
            if module.categorical
            else None
        )
        if module.kind == "ebt" and not validation:
            anchor = categorical_anchors if module.categorical else energy_anchors
            records = anchor(
                module.energy(observed),
                x,
                context,
                nodes,
                candidate,
                classes if module.categorical else target_tensor,
                trajectory,
            )
            for record in records:
                record["graph"] += offset
            anchors.extend(records)
            offset += len(x)
        target = target_tensor.cpu().numpy()
        mask = candidate.mask.cpu().numpy()
        for step in samples:
            z, energy, norm, elapsed, grad = trajectory[step]
            if module.categorical:
                categorical_batches[step].append((z.cpu().numpy(), classes.cpu().numpy()))
            z = module.binary_scores(z)
            if module.categorical and grad is not None:
                # Derivative along the gradient of the marginal existence logit.
                weights = trajectory[step][0][..., 1:].softmax(-1)
                grad = (grad[..., 1:] * weights).sum(-1) - grad[..., 0]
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
                    module.binary_scores(trajectory[step - 1][0]).cpu().numpy() if step else None,
                )
            )
        if module.categorical and not validation and not examples:
            shown = sorted({0, min(calibration_step, max(budgets)), max(budgets)})
            decoded = {
                step: candidate.adjacency(trajectory[step][0]).argmax(-1).cpu() for step in shown
            }
            for i in range(min(3, len(x))):
                keep = batch["nodes"][i]
                panels = {"Observed": batch["context_bonds"][i][keep][:, keep].numpy()}
                panels.update(
                    {f"Step {step}": a[i][keep][:, keep].numpy() for step, a in decoded.items()}
                )
                panels["Target"] = batch["target_bonds"][i][keep][:, keep].numpy()
                types = batch["x"][i, keep].argmax(-1).tolist()
                plot_bond_panels(types, panels, output / f"typed_molecule_{i}.png")
        if not examples:
            for index in range(min(3, len(x))):
                examples.append(
                    (
                        batch["target"][index].numpy(),
                        batch["context"][index].numpy(),
                        x[index, nodes[index]].argmax(-1).cpu().tolist(),
                        {
                            step: Candidate(context, nodes)
                            .adjacency(module.binary_scores(trajectory[step][0]))[index]
                            .cpu()
                            .numpy()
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
        all_logits, all_targets, all_masks = (np.concatenate(a) for a in (logits, targets, masks))
        row["exact_binary_recovery"] = float(
            np.all(((all_logits >= 0) == all_targets) | ~all_masks, 1).mean()
        )
        if module.categorical:
            packed, labels = (
                np.concatenate(a) for a in zip(*categorical_batches[step], strict=True)
            )
            stats = categorical_metrics(packed, labels, all_masks)
            category_details[step] = {
                key: stats.pop(key) for key in ("classes", "confusion_matrix")
            }
            row.update(stats)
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
    if category_details:
        (output / "categorical_metrics.json").write_text(json.dumps(category_details, indent=2))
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
                for name in sorted({r["candidate"] for r in anchors if r["scale"] == scale})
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
    parser.add_argument("--evaluation-manifest", type=Path)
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
    if args.evaluation_manifest and (args.command != "evaluate" or args.validation_only):
        parser.error("--evaluation-manifest is for held-out test evaluation")
    if args.command != "train" and (args.train_steps is not None or args.variant is not None):
        parser.error("--train-steps and --variant apply only to new training")
    if args.command == "train":
        config = yaml.safe_load(args.config.read_text())
        if config["data"].get("evaluation_manifest"):
            parser.error("Reserved cohorts are available only when evaluating a frozen checkpoint")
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
    revision = None
    if which("git"):
        revision = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
            ).stdout.strip()
            or None
        )
    (args.output / "provenance.json").write_text(
        json.dumps(
            {
                "git_revision": revision,
                "source_checkpoint": str(args.checkpoint) if args.checkpoint else None,
                "evaluation_split": "validation" if args.validation_only else "test",
            },
            indent=2,
        )
    )
    if config.get("task", {}).get("representation") == "bond_types":
        config["data"]["typed_bonds"] = True
    if args.evaluation_manifest:
        config["data"]["evaluation_manifest"] = str(args.evaluation_manifest)
    data = MolecularDataModule(config["data"], config["seed"])
    data.setup()
    counts = {name: split.class_counts() for name, split in data.splits.items()}
    (args.output / "class_counts.json").write_text(json.dumps(counts, indent=2))
    if args.command == "train":
        if config["data"].get("typed_bonds"):
            counts_expected = np.zeros(BOND_CLASSES)
            for _, target, nodes in data.splits["train"].graphs:
                labels = target.triu(1)
                bonds = np.bincount(labels[labels > 0].numpy(), minlength=BOND_CLASSES)
                edges = bonds.sum()
                size = int(nodes.sum())
                counts_expected[0] += size * (size - 1) // 2 - edges
                counts_expected[1:] += (
                    bonds[1:] * removal_count(edges, data.splits["train"].rate) / edges
                )
            (args.output / "expected_training_class_counts.json").write_text(
                json.dumps(counts_expected.tolist())
            )
            if config.get("task", {}).get("prediction") == "categorical":
                prior = counts_expected + 1
                prior = prior / prior.sum()
                if "no_bond_prior" in refine_cfg:
                    empty = float(refine_cfg["no_bond_prior"])
                    if not 0 < empty < 1:
                        parser.error("refinement.no_bond_prior must lie strictly between 0 and 1")
                    prior[1:] *= (1 - empty) / prior[1:].sum()
                    prior[0] = empty
                refine_cfg["class_prior"] = prior.tolist()
        module = LinkPrediction(config, args.kind)
        (args.output / "config.yaml").write_text(yaml.safe_dump(config))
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
