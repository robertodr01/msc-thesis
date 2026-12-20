"""Train, evaluate, and compare the reference Graph-EBT and RWPE controls."""

import argparse
import csv
import hashlib
import json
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

from graph_ebt_rwpe.data import MolecularDataModule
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
    write_json(output / "examples.json", examples)


class TrainingEpoch(pl.Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        trainer.datamodule.splits["train"].epoch = trainer.current_epoch + 1


def run(config, output, *, accelerator=None, checkpoint=None, reuse=True):
    """Run a configuration, or evaluate a selected checkpoint in a separate directory."""
    if checkpoint is not None:
        module = LinkPrediction.load_from_checkpoint(checkpoint, map_location="cpu")
        config = module.config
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
    identity = dict(config=config, device=manager.metadata())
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
        dict(split=name, nodes=int(nodes.sum()), bonds=int(target.sum()) // 2)
        for name, split in data.splits.items()
        for _, target, nodes in split.graphs
    ]
    write_csv(output / "dataset_graphs.csv", sizes)
    selected = output / "selected.ckpt"
    training_time = training_peak = None
    if checkpoint is None:
        kind = "baseline" if config["variant"] == "direct" else "ebt"
        module = LinkPrediction(config, kind)
        best = ModelCheckpoint(
            dirpath=output / "checkpoints",
            filename="best",
            monitor="val_bce",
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
            enable_progress_bar=False,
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
    evaluate(module, data, manager, output)
    write_json(
        complete,
        dict(
            fingerprint=fingerprint,
            training_seconds=training_time,
            training_peak_bytes=training_peak,
            parameters=sum(p.numel() for p in module.parameters()),
            backend=manager.accelerator,
            variant=config["variant"],
            seed=config["seed"],
            walk_length=config["rwpe"]["walk_length"],
            checkpoint=selected.name,
        ),
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate", "plot"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--walk-lengths", nargs="+", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--runs", nargs="+", type=Path)
    parser.add_argument("--accelerator", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    from graph_ebt_rwpe.plots import plot_cohort

    if args.command == "plot":
        if not args.runs:
            parser.error("plot requires --runs")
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
            )
        ]
    else:
        path = args.config
        if path == DEFAULT_CONFIG and not path.exists():
            path = Path(__file__).with_name("qm9_rwpe.yaml")
        config = yaml.safe_load(path.read_text())
        rwpe = config.get("rwpe", {})
        default_variant = (
            "detached"
            if rwpe.get("mode") == "candidate" and rwpe.get("detach")
            else rwpe.get("mode", "none")
        )
        paths = [
            run(
                variant_config(config, variant, seed, walk_length=k, smoke=args.smoke),
                args.output,
                accelerator=args.accelerator,
                reuse=not args.force,
            )
            for variant in (args.variants or [default_variant])
            for seed in (args.seeds or [config["seed"]])
            for k in (args.walk_lengths or [None])
        ]
    for path in paths:
        print(path)
    plot_cohort(paths, args.output / "figures")


if __name__ == "__main__":
    main()
