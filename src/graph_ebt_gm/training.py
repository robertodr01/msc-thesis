"""Reproducible validation-first Graph-EBT gradient matching runs."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import lightning.pytorch as pl
import torch
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from graph_ebt_gm.evaluation import evaluate, write_csv
from graph_ebt_gm.landscape import run_landscape
from graph_ebt_gm.model import GradientMatchingEBT
from graph_energy.data import MolecularDataModule
from graph_energy.models.selection import model_options
from graph_energy.profiling import FitProfile, allocated
from graph_energy.utils.device import DeviceManager

EXPERIMENTS = {
    "prior": ("none", 1, False),
    "ebt": ("none", 1, False),
    "transport": ("transport", 0, True),
    "residual": ("residual", 0, True),
    "ebt-transport": ("transport", 1, True),
    "ebt-residual": ("residual", 1, True),
    "direct": ("none", 1, False),
}


def configuration(
    path,
    experiment,
    *,
    smoke=False,
    seed=None,
    weight=None,
    epochs=None,
    batch_size=None,
    train_steps=None,
    samples=None,
):
    config = yaml.safe_load(Path(path).read_text())
    mode, weight_ebt, active = EXPERIMENTS[experiment]
    gm = config.setdefault("gradient_matching", {})
    gm.update(
        gradient_matching_mode=mode,
        lambda_ebt=gm.get("lambda_ebt", 1.0) if weight_ebt and active else weight_ebt,
        lambda_gm=(weight if weight is not None else gm.get("lambda_gm", 0.1)) if active else 0,
    )
    if not active:
        gm["warmup_epochs"] = 0
    config["model"].update(model_options("js-structural"))
    if smoke:
        config["data"].update(max_samples=40, batch_size=8, num_workers=0)
        config["model"].update(hidden_dim=16, num_layers=1)
        config["training"]["max_epochs"] = 1
        config["refinement"]["inference_steps"] = [0, 1, 2, 3, 4, 8]
    for section, key, value in (
        (config, "seed", seed),
        (config["training"], "max_epochs", epochs),
        (config["data"], "batch_size", batch_size),
        (config["data"], "max_samples", samples),
        (config["refinement"], "train_steps", train_steps),
    ):
        if value is not None:
            section[key] = value
    return config


def fit(
    config, experiment, output, accelerator="auto", initial_checkpoint=None, *, landscape=False
):
    if config["training"]["precision"] not in (32, "32", "32-true"):
        raise ValueError("Use FP32 for the higher-order objective")
    if config["refinement"]["train_steps"] < 1:
        raise ValueError("Training unroll must contain at least one step")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(config))
    pl.seed_everything(config["seed"], workers=True)
    manager = DeviceManager({"accelerator": accelerator})
    data = MolecularDataModule(config["data"], config["seed"])
    data.setup()
    model = GradientMatchingEBT(config, "baseline" if experiment == "direct" else "ebt")
    if initial_checkpoint:
        if experiment == "prior":
            raise ValueError("The fixed prior does not use a checkpoint")
        state = torch.load(initial_checkpoint, map_location="cpu", weights_only=False)
        old = state["hyper_parameters"]
        if old.get("kind", "ebt") != model.kind or old["config"]["model"] != config["model"]:
            raise ValueError("Initial checkpoint must have the same model configuration and head")
        model.on_load_checkpoint(state)
        model.load_state_dict(state["state_dict"], strict=True)
        model.match_rng.manual_seed(config["seed"] + 300_000)
    summary = {
        "experiment": experiment,
        "backend": manager.metadata(),
        "parameters": sum(p.numel() for p in model.parameters()) if experiment != "prior" else 0,
        "split_counts": {name: split.class_counts() for name, split in data.splits.items()},
        "split_sizes": {name: len(split) for name, split in data.splits.items()},
        "initial_checkpoint": str(initial_checkpoint) if initial_checkpoint else None,
        "protocol": "prior_only"
        if experiment == "prior"
        else ("fine_tuning" if initial_checkpoint else "from_scratch"),
        "selection_split": "validation",
    }
    if experiment != "prior":
        checkpoints = ModelCheckpoint(
            dirpath=output, filename="best", monitor="val_ap", mode="max", save_last=True
        )
        profile = FitProfile(manager)
        trainer = pl.Trainer(
            accelerator=manager.accelerator,
            devices=1,
            precision="32-true",
            max_epochs=config["training"]["max_epochs"],
            inference_mode=False,
            logger=CSVLogger(output, name="lightning"),
            callbacks=[checkpoints, profile],
            gradient_clip_val=config["training"]["gradient_clip_val"],
        )
        if manager.accelerator == "cuda":
            torch.cuda.reset_peak_memory_stats(manager.device)
        manager.synchronize()
        start = perf_counter()
        trainer.fit(model, datamodule=data)
        manager.synchronize()
        # The baseline profiler's forward count omits matching and on-policy sampling.
        stats = profile.summary(trainer, 0, perf_counter() - start)
        del stats["energy_evaluations"], stats["inner_gradients"]
        stats["allocated_after_fit"] = allocated(manager)
        stats["cuda_peak_allocated"] = (
            torch.cuda.max_memory_allocated(manager.device)
            if manager.accelerator == "cuda"
            else None
        )
        summary["fit_profile"] = stats
        copyfile(checkpoints.best_model_path, output / "checkpoint_best.pt")
        copyfile(checkpoints.last_model_path, output / "checkpoint_last.pt")
        with (Path(trainer.logger.log_dir) / "metrics.csv").open() as stream:
            metrics = list(csv.DictReader(stream))
        for prefix, filename in (
            ("train_", "training_metrics.csv"),
            ("val_", "validation_metrics.csv"),
        ):
            columns = ["epoch", "step", *[key for key in metrics[0] if key.startswith(prefix)]]
            write_csv(
                output / filename,
                [
                    {key: row[key] for key in columns}
                    for row in metrics
                    if any(row[key] for key in columns[2:])
                ],
            )
        model = GradientMatchingEBT.load_from_checkpoint(
            output / "checkpoint_best.pt", map_location="cpu"
        )
    scores = evaluate(
        model,
        data.val_dataloader(),
        manager,
        output,
        config["refinement"]["inference_steps"],
        prior_only=experiment == "prior",
        seed=config["seed"] + 1,
    )
    if landscape and experiment not in ("prior", "direct"):
        run_landscape(model, manager, output)
    eligible = [row for row in scores if row["ap"] is not None]
    summary["best_validation"] = max(eligible, key=lambda row: (row["ap"], -row["step"]))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/graph_ebt_gm.yaml"))
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="ebt-residual")
    parser.add_argument("--accelerator", choices=("cpu", "mps", "cuda", "auto"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--landscape", action="store_true")
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lambda-gm", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--train-steps", type=int)
    parser.add_argument("--samples", type=int)
    args = parser.parse_args()
    config = configuration(
        args.config,
        args.experiment,
        smoke=args.smoke,
        seed=args.seed,
        weight=args.lambda_gm,
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_steps=args.train_steps,
        samples=args.samples,
    )
    summary = fit(
        config,
        args.experiment,
        args.output,
        args.accelerator,
        args.initial_checkpoint,
        landscape=args.landscape,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
