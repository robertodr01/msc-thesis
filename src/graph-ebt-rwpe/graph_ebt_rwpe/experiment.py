"""Train, evaluate, and compare the reference Graph-EBT and RWPE controls."""

import argparse
import csv
import hashlib
import json
import math
from copy import deepcopy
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

from graph_ebt_rwpe.completion import (
    completion_report,
    exact_match_threshold,
    oracle_report,
    presence_logits,
)
from graph_ebt_rwpe.data import BOND_CLASSES, MolecularDataModule
from graph_ebt_rwpe.diagnostics import (
    component_stats,
    decompose_gradient,
    energy_landscape,
    gradient_stats,
    reconstruction,
    representation_stats,
    structural_encodings,
)
from graph_ebt_rwpe.lightning_module import LinkPrediction
from graph_ebt_rwpe.metrics import link_metrics
from graph_ebt_rwpe.ranking import energy_gaps
from graph_ebt_rwpe.refinement import Candidate, refine
from graph_ebt_rwpe.utils.device import DeviceManager

VARIANTS = ("none", "context", "candidate", "detached", "hybrid", "matched", "direct")
BUDGETS = (0, 1, 2, 3, 4, 8, 16, 32)
DEFAULT_CONFIG = Path("src/graph-ebt-rwpe/configs/qm9_rwpe.yaml")


def variant_config(config, variant, seed, *, walk_length=None, smoke=False):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    config = deepcopy(config)
    rwpe = config.get("rwpe", {})
    config.update(
        seed=seed,
        variant=variant,
        rwpe=dict(
            mode={"detached": "candidate", "direct": "none"}.get(variant, variant),
            walk_length=rwpe.get("walk_length", 8) if walk_length is None else walk_length,
            detach=variant == "detached",
        ),
    )
    if smoke:
        config["data"].update(max_samples=40, batch_size=8, num_workers=0)
        config["model"].update(hidden_dim=16, num_layers=1)
        config["training"].update(max_epochs=1)
    return config


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
            )
            writer.writeheader()
            writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def model_inputs(batch, manager):
    return manager.move(tuple(batch[k] for k in ("x", "context", "nodes")))


@torch.no_grad()
def validation_threshold(module, data, manager):
    """Select a logit threshold on validation at the training budget."""
    generator = torch.Generator().manual_seed(module.config["seed"] + 1)
    scores, labels = [], []
    for batch in data.val_dataloader():
        x, context, nodes = model_inputs(batch, manager)
        c = Candidate(context, nodes)
        initial = c.initialize(module.config["refinement"]["init_std"], generator)
        z = module.predict_edges(x, context, nodes, initial=initial)
        target = manager.move(batch["target"])[:, c.i, c.j]
        scores.extend(z[c.mask].cpu().tolist())
        labels.extend(target[c.mask].cpu().tolist())
    if np.unique(labels).size < 2:
        return 0.0
    p, r, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thresholds[f1.argmax()])


def memory_peak(manager):
    return manager.memory()["peak_allocated_bytes"]


def reset_peak(manager):
    if manager.accelerator == "cuda":
        torch.cuda.reset_peak_memory_stats(manager.device)


@torch.no_grad()
def benchmark(module, data, manager, budgets):
    generator = torch.Generator().manual_seed(module.config["seed"] + 2)
    elapsed = dict.fromkeys(budgets, 0.0)
    peaks = dict.fromkeys(budgets)
    for batch in data.test_dataloader():
        x, context, nodes = model_inputs(batch, manager)
        c = Candidate(context, nodes)
        initial = c.initialize(module.config["refinement"]["init_std"], generator)
        # Benchmark independent runs, excluding diagnostics, loaders, and Gaussian initialization.
        for step in budgets:
            reset_peak(manager)
            manager.synchronize()
            start = perf_counter()
            module.predict_edges(x, context, nodes, initial=initial, steps=step)
            manager.synchronize()
            elapsed[step] += perf_counter() - start
            peak = memory_peak(manager)
            if peak is not None:
                peaks[step] = max(peaks[step] or 0, peak)

    return elapsed, peaks


def save_completion(output, arrays, threshold, step_size, max_step=None):
    rows, graphs = completion_report(arrays, threshold, step_size, max_step)
    write_csv(output / "completion.csv", rows)
    write_csv(output / "completion_graphs.csv", graphs)
    write_csv(output / "oracle_diagnosis.csv", oracle_report(arrays, threshold, max_step))
    return rows


@torch.no_grad()
def evaluate_typed(module, data, manager, output, *, validation_only=False):
    module = manager.move(module).eval().requires_grad_(False)
    settings = module.config["refinement"]
    seed = module.config["seed"]

    def batches(loader, seed_offset, steps):
        rng = torch.Generator().manual_seed(seed + seed_offset)
        for batch in loader:
            x, context, nodes = model_inputs(batch, manager)
            candidate = Candidate(context, nodes)
            initial = candidate.initialize(settings["init_std"], rng)
            _, history = refine(
                module.model,
                x,
                context,
                nodes,
                steps,
                settings["step_size"],
                initial=initial,
                capture=range(steps + 1),
            )
            target = manager.move(batch["target"])[:, candidate.i, candidate.j]
            yield (x, context, nodes), candidate, target, history

    train_steps = settings["train_steps"]
    maximum = max(train_steps, *settings["inference_steps"])
    val = list(batches(data.val_dataloader(), 1, maximum if validation_only else train_steps))
    threshold = exact_match_threshold(
        np.concatenate([history[train_steps][0].cpu().numpy() for _, _, _, history in val]),
        np.concatenate([target.cpu().numpy() for _, _, target, _ in val]),
        np.concatenate([c.mask.cpu().numpy() for _, c, _, _ in val]),
    )
    write_json(
        output / "threshold.json",
        dict(
            metric="validation_typed_exact_match",
            step=train_steps,
            presence_logit=threshold,
        ),
    )
    arrays = {}
    anchors = []
    offset = 0
    if validation_only:
        evaluation = iter(val)
    else:
        del val
        evaluation = batches(data.test_dataloader(), 2, maximum)
    probes = []
    for inputs, candidate, target, history in evaluation:
        x, context, nodes = inputs
        target_logits = 8.0 * torch.nn.functional.one_hot(target, BOND_CLASSES) - 4.0
        context_logits = (
            8.0 * torch.nn.functional.one_hot(torch.zeros_like(target), BOND_CLASSES) - 4.0
        )
        clean_energy, context_energy = (
            module.model(x, context, candidate.adjacency(probe), nodes).cpu().tolist()
            for probe in (target_logits, context_logits)
        )
        anchors.extend(
            dict(graph=offset + index, relaxed_target_energy=clean, relaxed_context_energy=observed)
            for index, (clean, observed) in enumerate(
                zip(clean_energy, context_energy, strict=True)
            )
        )
        for step, (logits, energy, _, _, gradient) in history.items():
            for kind, (gap, valid) in energy_gaps(
                module.model, inputs, candidate, logits, target
            ).items():
                for index, value in enumerate(gap.masked_fill(~valid, torch.nan).cpu().tolist()):
                    if np.isfinite(value):
                        probes.append(
                            dict(
                                step=step,
                                graph=offset + index,
                                edit=kind,
                                energy_gap=value,
                                correct_order=value > 0,
                            )
                        )
            batch_arrays = dict(
                logits=logits,
                energy=energy,
                gradient=gradient,
                target=target,
                mask=candidate.mask,
            )
            if module.model.encoder.mode in {"candidate", "hybrid"}:
                parts = decompose_gradient(module.model, *inputs, candidate, logits)
                batch_arrays.update(zip(("total", "direct", "structural"), parts, strict=True))
            for key, tensor in batch_arrays.items():
                arrays.setdefault(f"{key}_{step}", []).append(tensor.cpu().numpy())
        offset += len(x)
    packed = {key: np.concatenate(parts) for key, parts in arrays.items()}
    rows = save_completion(output, packed, threshold, settings["step_size"])
    for row in rows:
        step = row["step"]
        logits, target, mask = (packed[f"{key}_{step}"] for key in ("logits", "target", "mask"))
        metrics = link_metrics(presence_logits(logits), target > 0, mask, threshold=threshold)
        row.update(average_precision=metrics["average_precision"], roc_auc=metrics["roc_auc"])
    write_csv(output / "trajectory.csv", rows)
    write_csv(output / "energy_anchors.csv", anchors)
    write_csv(output / "energy_ranking_graphs.csv", probes)
    probe_summary = []
    for step in range(maximum + 1):
        for kind in ("connectivity", "bond_type"):
            gaps = np.array(
                [r["energy_gap"] for r in probes if r["step"] == step and r["edit"] == kind]
            )
            probe_summary.append(
                dict(
                    step=step,
                    edit=kind,
                    pair_count=len(gaps),
                    correct_order_fraction=float((gaps > 0).mean()) if len(gaps) else None,
                    mean_energy_gap=float(gaps.mean()) if len(gaps) else None,
                )
            )
    write_csv(output / "energy_ranking.csv", probe_summary)
    np.savez_compressed(output / "diagnostics.npz", **packed)


@torch.no_grad()
def evaluate(module, data, manager, output):
    module = manager.move(module).eval().requires_grad_(False)
    config, is_ebt = module.config, module.kind == "ebt"
    settings = config["refinement"]
    budgets = (
        sorted(set(settings["inference_steps"]) | {settings["train_steps"]}) if is_ebt else [0]
    )
    maximum = max(budgets)
    threshold = validation_threshold(module, data, manager)
    generator = torch.Generator().manual_seed(config["seed"] + 2)
    per_step = {step: [] for step in range(maximum + 1)}
    per_graph, landscapes, components, examples = [], [], [], []
    elapsed, peaks = benchmark(module, data, manager, budgets)
    offset = 0

    for batch in data.test_dataloader():
        x, context, nodes = model_inputs(batch, manager)
        c = Candidate(context, nodes)
        initial = c.initialize(settings["init_std"], generator)
        if is_ebt:
            _, history = refine(
                module.model,
                x,
                context,
                nodes,
                maximum,
                settings["step_size"],
                initial=initial,
                capture=range(maximum + 1),
            )
        else:
            history = {0: (module.predict_edges(x, context, nodes), None, None, None, None)}

        clean = manager.move(batch["target"])
        packed = clean[:, c.i, c.j]
        target, mask, valid_nodes = (t.cpu().numpy() for t in (packed, c.mask, nodes))
        if is_ebt:
            for name, alpha, z, energy in energy_landscape(
                module.model, x, context, nodes, c, initial, packed
            ):
                z = z.cpu().numpy()
                for index, value in enumerate(energy.cpu().tolist()):
                    if np.isfinite(value):
                        landscapes.append(
                            dict(
                                graph=offset + index,
                                probe=name,
                                coordinate=alpha,
                                energy=value,
                                **reconstruction(z[index], target[index], mask[index]),
                            )
                        )

        for step, (z, energy, _, _, grad) in history.items():
            adjacency = c.adjacency(z)
            pe = structural_encodings(
                context, adjacency, clean, nodes, config["rwpe"]["walk_length"]
            )
            arrays = dict(logits=z.cpu().numpy(), target=target, mask=mask, nodes=valid_nodes)
            arrays.update(
                dict(zip(("context_rwpe", "candidate_rwpe", "target_rwpe"), pe, strict=True))
            )
            if is_ebt:
                arrays.update(energy=energy.cpu().numpy(), gradient=grad.cpu().numpy())
                if module.model.encoder.mode in {"candidate", "hybrid"}:
                    total, direct, structural = (
                        value.cpu().numpy()
                        for value in decompose_gradient(module.model, x, context, nodes, c, z)
                    )
                    arrays.update(total=total, direct=direct, structural=structural)
                    for index in range(len(x)):
                        stats = component_stats(
                            total[index],
                            direct[index],
                            structural[index],
                            target[index],
                            mask[index],
                        )
                        components.append(dict(step=step, graph=offset + index, **stats))
            per_step[step].append(arrays)
            for index in range(len(x)):
                row = dict(step=step, graph=offset + index)
                row.update(reconstruction(arrays["logits"][index], target[index], mask[index]))
                row.update(representation_stats(*(p[index] for p in pe), valid_nodes[index]))
                if is_ebt:
                    row["energy"] = float(arrays["energy"][index])
                    row.update(
                        gradient_stats(arrays["gradient"][index], target[index], mask[index])
                    )
                per_graph.append(row)
        if offset == 0:
            for index in range(min(3, len(x))):
                examples.append(
                    dict(
                        target=batch["target"][index].tolist(),
                        context=batch["context"][index].tolist(),
                        atoms=x[index, nodes[index]].argmax(-1).cpu().tolist(),
                        candidates={
                            step: c.adjacency(history[step][0])[index].cpu().tolist()
                            for step in budgets
                        },
                        reconstructed={
                            step: c.adjacency(
                                torch.where(history[step][0] >= threshold, torch.inf, -torch.inf)
                            )[index]
                            .int()
                            .cpu()
                            .tolist()
                            for step in budgets
                        },
                    )
                )
        offset += len(x)

    rows = []
    arrays_out = {}
    parameters = sum(p.numel() for p in module.parameters())
    for step, batches in per_step.items():
        arrays = {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
        arrays_out.update({f"{key}_{step}": value for key, value in arrays.items()})
        z, target, mask = (arrays[key] for key in ("logits", "target", "mask"))
        row = dict(step=step, requested_budget=step in budgets, parameters=parameters)
        row.update(link_metrics(z, target, mask, threshold=threshold))
        scores, labels = z[mask], target[mask]
        predicted = scores >= threshold
        for label, name in ((1, "true_positive"), (0, "false_positive")):
            selected = scores[predicted & (labels == label)]
            row[f"{name}_probability"] = (
                float(np.exp(-np.logaddexp(0, -selected)).mean()) if len(selected) else None
            )
        if is_ebt:
            row.update(gradient_stats(arrays["gradient"], target, mask))
            row["mean_energy"] = float(arrays["energy"].mean())
        if step in elapsed:
            row.update(seconds_per_graph=elapsed[step] / offset, peak_inference_bytes=peaks[step])
        rows.append(row)
    write_csv(output / "trajectory.csv", rows)
    write_csv(output / "graphs.csv", per_graph)
    write_csv(output / "landscape.csv", landscapes)
    write_csv(output / "decomposition.csv", components)
    np.savez_compressed(output / "diagnostics.npz", **arrays_out)
    save_completion(output, arrays_out, threshold, settings["step_size"])
    write_json(output / "examples.json", examples)


class TrainingEpoch(pl.Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        trainer.datamodule.splits["train"].epoch = trainer.current_epoch + 1


def run(
    config,
    output,
    *,
    accelerator=None,
    checkpoint=None,
    reuse=True,
    progress_bar=False,
    validation_only=False,
):
    """Run a configuration, or evaluate a selected checkpoint in a separate directory."""
    if checkpoint is not None:
        module = LinkPrediction.load_from_checkpoint(checkpoint, map_location="cpu")
        config = module.config
    if validation_only and not config["data"].get("typed"):
        raise ValueError("Validation-only evaluation requires typed completion")
    settings = config["training"]
    if settings["devices"] != 1 or str(settings["precision"]) not in ("32", "32-true"):
        raise ValueError("This experiment uses one device in FP32")
    refinement = config["refinement"]
    if (
        refinement["train_steps"] < 1
        or not refinement["inference_steps"]
        or min(refinement["inference_steps"]) < 0
        or min(refinement["step_size"], refinement["init_std"]) <= 0
    ):
        raise ValueError("Invalid refinement settings")
    manager = DeviceManager({"accelerator": accelerator or settings["accelerator"]})
    identity = dict(config=config, device=manager.metadata(), validation_only=validation_only)
    if checkpoint is not None:
        identity["checkpoint_sha256"] = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    code = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        code.update(path.read_bytes())
    identity["code_sha256"] = code.hexdigest()
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    output = (
        Path(output)
        / f"{config['variant']}-k{config['rwpe']['walk_length']}-s{config['seed']}-{fingerprint}"
    )
    complete = output / "run.json"
    if reuse and complete.exists():
        return output
    if complete.exists():
        complete.unlink()
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump(config))
    write_json(output / "hardware.json", identity["device"])
    pl.seed_everything(config["seed"], workers=True)
    data = MolecularDataModule(config["data"], config["seed"])
    data.setup()
    write_json(
        output / "dataset.json",
        {
            name: dict(graphs=len(split), **split.class_counts())
            for name, split in data.splits.items()
        },
    )
    sizes = [
        dict(split=name, nodes=int(nodes.sum()), bonds=int(target.count_nonzero()) // 2)
        for name, split in data.splits.items()
        for _, target, nodes in split.graphs
    ]
    write_csv(output / "dataset_graphs.csv", sizes)
    selected = output / "selected.ckpt"
    training_time = training_peak = None
    if checkpoint is None:
        if progress_bar:
            weight = config.get("ranking", {}).get("weight", 0.0)
            print(
                f"Training {output.name} on {manager.accelerator} (ranking={weight:g})", flush=True
            )
        kind = "baseline" if config["variant"] == "direct" else "ebt"
        module = LinkPrediction(config, kind)
        best = ModelCheckpoint(
            dirpath=output / "checkpoints",
            filename="best",
            monitor=f"val_{module.loss_name}",
            mode="min",
        )
        trainer = pl.Trainer(
            accelerator=manager.accelerator,
            devices=1,
            precision="32-true",
            inference_mode=False,
            max_epochs=settings["max_epochs"],
            gradient_clip_val=settings["gradient_clip_val"],
            logger=CSVLogger(output, name="lightning"),
            callbacks=[best, TrainingEpoch()],
            enable_progress_bar=progress_bar,
            enable_model_summary=False,
        )
        reset_peak(manager)
        manager.synchronize()
        start = perf_counter()
        trainer.fit(module, datamodule=data)
        manager.synchronize()
        training_time = perf_counter() - start
        training_peak = memory_peak(manager)
        copyfile(best.best_model_path, selected)
        module = LinkPrediction.load_from_checkpoint(selected, map_location="cpu")
    else:
        copyfile(checkpoint, selected)
    if module.typed:
        evaluate_typed(module, data, manager, output, validation_only=validation_only)
    else:
        evaluate(module, data, manager, output)
    write_json(
        complete,
        dict(
            fingerprint=fingerprint,
            training_seconds=training_time,
            training_peak_bytes=training_peak,
            parameters=sum(p.numel() for p in module.parameters()),
            backend=manager.accelerator,
            typed=module.typed,
            split="validation" if validation_only else "test",
            ranking_weight=config.get("ranking", {}).get("weight", 0.0),
            variant=config["variant"],
            seed=config["seed"],
            walk_length=config["rwpe"]["walk_length"],
            checkpoint=selected.name,
        ),
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate", "plot", "analyze-completion"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--walk-lengths", nargs="+", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--runs", nargs="+", type=Path)
    parser.add_argument("--accelerator", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--typed", action="store_true", help="Train on five bond classes and steps 0-3"
    )
    parser.add_argument("--max-step", type=int, help="Limit offline analysis to the given step")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validation-only", action="store_true", help="Evaluate only validation")
    parser.add_argument(
        "--ranking-weights", type=float, nargs="+", help="Sweep typed ranking weights"
    )
    parser.add_argument("--ranking-margin", type=float, default=1.0, help="Energy gap margin")
    parser.add_argument("--epochs", type=int, help="Override the training epoch budget")
    parser.add_argument("--progress-bar", action="store_true", help="Show training progress")
    args = parser.parse_args()
    from graph_ebt_rwpe.plots import plot_cohort, plot_completion, plot_ranking_sweep

    if args.ranking_weights is not None:
        if args.command != "train" or not args.typed:
            parser.error("--ranking-weights applies to train --typed")
        if any(not math.isfinite(w) or w < 0 for w in args.ranking_weights):
            parser.error("Ranking weights must be finite and nonnegative")
        if len(set(args.ranking_weights)) != len(args.ranking_weights):
            parser.error("Ranking weights must be unique")
        if len(args.ranking_weights) > 2 and not args.validation_only:
            parser.error("Use --validation-only for a sweep with more than two weights")
        if sum(w > 0 for w in args.ranking_weights) > 1 and not args.validation_only:
            parser.error("Select one positive ranking weight on validation before testing")
        if not math.isfinite(args.ranking_margin) or args.ranking_margin <= 0:
            parser.error("Ranking margin must be finite and positive")
    if args.epochs is not None and (args.epochs < 1 or args.command != "train"):
        parser.error("--epochs requires train and a positive epoch count")

    if args.command == "analyze-completion":
        if not args.runs:
            parser.error("analyze-completion requires --runs")
        for path in args.runs:
            config = yaml.safe_load((path / "config.yaml").read_text())
            if (path / "threshold.json").exists():
                cutoff = json.loads((path / "threshold.json").read_text())["presence_logit"]
            else:
                with (path / "trajectory.csv").open(newline="") as handle:
                    cutoff = float(next(csv.DictReader(handle))["validation_logit_threshold"])
            destination = args.output / path.name
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / "run.json", json.loads((path / "run.json").read_text()))
            with np.load(path / "diagnostics.npz") as arrays:
                save_completion(
                    destination, arrays, cutoff, config["refinement"]["step_size"], args.max_step
                )
        plot_completion([args.output / path.name for path in args.runs], args.output)
        return
    if args.command == "plot":
        if not args.runs:
            parser.error("plot requires --runs")
        if any(json.loads((path / "run.json").read_text()).get("typed") for path in args.runs):
            args.output.mkdir(parents=True, exist_ok=True)
            plot_completion(args.runs, args.output)
        else:
            plot_cohort(args.runs, args.output)
        return
    if args.command == "evaluate":
        if not args.checkpoint:
            parser.error("evaluate requires --checkpoint")
        paths = [
            run(
                None,
                args.output,
                accelerator=args.accelerator,
                checkpoint=args.checkpoint,
                reuse=not args.force,
                validation_only=args.validation_only,
            )
        ]
    else:
        path = args.config
        if path == DEFAULT_CONFIG and not path.exists():
            path = Path(__file__).with_name("qm9_rwpe.yaml")
        config = yaml.safe_load(path.read_text())
        if args.typed:
            config["data"]["typed"] = True
            config["refinement"].update(train_steps=3, inference_steps=[0, 1, 2, 3])
        if config["data"].get("typed") and "direct" in (args.variants or []):
            parser.error("Typed completion requires an energy variant")
        rwpe = config.get("rwpe", {})
        default_variant = (
            "detached"
            if rwpe.get("mode") == "candidate" and rwpe.get("detach")
            else rwpe.get("mode", "none")
        )
        variants = args.variants or (["candidate"] if args.ranking_weights else [default_variant])
        weights = args.ranking_weights if args.ranking_weights is not None else [None]
        paths = []
        for variant in variants:
            for seed in args.seeds or [config["seed"]]:
                for k in args.walk_lengths or [None]:
                    for weight in weights:
                        settings = variant_config(
                            config, variant, seed, walk_length=k, smoke=args.smoke
                        )
                        if args.epochs is not None:
                            settings["training"]["max_epochs"] = args.epochs
                        output = args.output
                        if weight is not None:
                            settings["ranking"] = dict(weight=weight, margin=args.ranking_margin)
                            output = output / f"ranking-{weight!r}"
                        paths.append(
                            run(
                                settings,
                                output,
                                accelerator=args.accelerator,
                                reuse=not args.force,
                                progress_bar=args.progress_bar,
                                validation_only=args.validation_only,
                            )
                        )
    for path in paths:
        print(path)
    if args.ranking_weights is not None:
        plot_ranking_sweep(paths, args.output)
    elif any(json.loads((path / "run.json").read_text()).get("typed") for path in paths):
        plot_completion(paths, args.output)
    else:
        plot_cohort(paths, args.output / "figures")


if __name__ == "__main__":
    main()
