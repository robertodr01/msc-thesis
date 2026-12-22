"""Validation sweeps, short retraining pilots and shared-pool verification."""

import argparse
import csv
import gzip
import hashlib
import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copyfile

import lightning.pytorch as pl
import numpy as np
import torch
from graph_ebt_rwpe.data import MolecularDataModule
from graph_ebt_rwpe.experiment import model_inputs, write_csv, write_json
from graph_ebt_rwpe.lightning_module import LinkPrediction
from graph_ebt_rwpe.reranking import select_proposals
from graph_ebt_rwpe.utils.device import DeviceManager
from graph_ebt_rwpe.warm_start import threshold
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from graph_ebt_aligned import OFFICIAL_COMMIT
from graph_ebt_aligned.dynamics import PROFILES, TypedCandidate, initialize, refine, train_marginal
from graph_ebt_aligned.metrics import analyze
from graph_ebt_aligned.training import AlignedModel, Indexed, load_aligned, overfit

STEPS = (0, 1, 2, 3, 4, 8, 16, 32)
ALPHAS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10)
MODES = ("logit_gradient", "official_ebt_gradient")


def load_reference(path, manager):
    return (
        manager.move(LinkPrediction.load_from_checkpoint(path, map_location="cpu"))
        .eval()
        .requires_grad_(False)
    )


def provenance(args, manager, config):
    paths = [args.ebt, args.direct, args.aligned, args.control_aligned]
    fingerprint = hashlib.sha256()
    package_paths = (
        Path(__file__).parent,
        Path(__file__).resolve().parents[2] / "graph-ebt-rwpe" / "graph_ebt_rwpe",
    )
    for base in package_paths:
        for path in sorted(base.rglob("*.py")):
            fingerprint.update(str(path.relative_to(base)).encode())
            fingerprint.update(path.read_bytes())
    return dict(
        official_commit=OFFICIAL_COMMIT,
        local_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        local_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
        local_source_sha256=fingerprint.hexdigest(),
        checkpoints={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths if path
        },
        device=manager.metadata(),
        config=config,
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )


def materialize(data, split, limit, manager, direct):
    subset = data.splits[split]
    if limit is not None:
        subset = Subset(subset, range(min(limit, len(subset))))
    records = []
    with torch.no_grad():
        for batch in DataLoader(subset, batch_size=data.cfg["batch_size"]):
            inputs = model_inputs(batch, manager)
            candidate = TypedCandidate(*inputs[1:])
            proposal = direct.predict_edges(*inputs) if direct is not None else None
            target = manager.move(batch["target"])[:, candidate.i, candidate.j]
            records.append((inputs, candidate, proposal, target))
    return records


def collect(
    records,
    model,
    spec,
    budgets,
    seed,
    cutoff,
    walk,
    *,
    marginal=None,
    alpha=None,
    norm=None,
    oracle=False,
    init_std=1.0,
):
    rng = torch.Generator().manual_seed(seed)
    states = {step: {} for step in budgets}
    all_contexts, all_nodes, all_targets = [], [], []
    for inputs, candidate, proposal, target in records:
        # Keep initialization and inner noise streams separate across ablations.
        initial = initialize(
            candidate, rng, method=spec.initial, std=init_std, marginal=marginal, warm=proposal
        )
        noise_rng = torch.Generator().manual_seed(seed + 50000 + len(all_targets))
        _, history = refine(
            model,
            inputs,
            initial,
            spec,
            rng=noise_rng,
            alpha=alpha,
            norm=norm,
            diagnostics=True,
            capture=set(budgets),
            oracle_target=target if oracle else None,
        )
        for step, state in history.items():
            for key, tensor in vars(state).items():
                states[step].setdefault(key, []).append(tensor.cpu())
        all_contexts.append(inputs[1].cpu())
        all_nodes.append(inputs[2].cpu())
        all_targets.append(target.cpu())
    nodes = torch.cat(all_nodes)
    candidate = TypedCandidate(torch.cat(all_contexts), nodes)
    # The metric routine needs context and node mask only.
    inputs = None, candidate.context, nodes
    return analyze(states, candidate, inputs, torch.cat(all_targets), cutoff, walk)


def save_sweep(args, reference, data, direct, manager, cutoff, info):
    if args.split != "val" or direct is None:
        raise ValueError("Frozen sweeps require validation and a direct checkpoint")
    records = materialize(data, "val", args.limit, manager, direct)
    batches = [
        (initial, mode, a, False)
        for initial in args.initializations
        for mode in MODES
        for a in args.alphas
    ]
    if not args.no_oracle:
        batches.extend(
            (i, "logit_gradient", a, True) for i in ("gaussian", "warm") for a in (1, 10)
        )
    marginal = None
    if "marginal" in args.initializations:
        marginal, counts = train_marginal(data.splits["train"])
        write_json(
            args.output / "marginal.json", dict(prior=marginal.tolist(), counts=counts.tolist())
        )
    rows = []
    with gzip.open(args.output / "graphs.csv.gz", "wt", newline="") as handle:
        writer = None
        for initial, mode, a, oracle in tqdm(batches, desc="Frozen validation sweep"):
            label = dict(initial=initial, mode=mode, alpha=a, oracle=oracle)
            spec = replace(
                PROFILES["A0"], initial=initial, mode=mode, alpha=a, steps=max(args.budgets)
            )
            summary, graphs = collect(
                records,
                reference.model,
                spec,
                args.budgets,
                args.seed + 1,
                cutoff,
                reference.model.encoder.walk_length,
                marginal=marginal,
                oracle=oracle,
            )
            rows.extend(label | row for row in summary)
            if writer is None:
                fields = list(dict.fromkeys(k for row in graphs for k in row))
                writer = csv.DictWriter(handle, fieldnames=[*label, *fields])
                writer.writeheader()
            writer.writerows(label | row for row in graphs)
    write_csv(args.output / "trajectory.csv", rows)
    write_json(
        args.output / "run.json",
        info | {"cutoff": cutoff, "graphs": sum(len(r[-1]) for r in records)},
    )


def verify(args, records, base_network, aligned, cutoff):
    rng = torch.Generator().manual_seed(args.seed + 500_000)
    rows = []
    for inputs, candidate, proposal, target in tqdm(records, desc="Shared pools"):
        seed_state = rng.get_state()
        pool, base_choice, probability = select_proposals(
            base_network,
            inputs,
            candidate,
            proposal,
            cutoff,
            8,
            4.0,
            rng,
        )
        rng.set_state(seed_state)
        other_pool, aligned_choice, _ = select_proposals(
            aligned.network,
            inputs,
            candidate,
            proposal,
            cutoff,
            8,
            4.0,
            rng,
        )
        if not torch.equal(pool, other_pool):
            raise RuntimeError("The candidate pools must match")
        errors = ((pool != target.cpu()[..., None]) & candidate.mask.cpu()[..., None]).sum(1)
        graph = torch.arange(len(errors))
        for values in zip(
            errors.min(1).values,
            errors[graph, probability],
            errors[graph, base_choice],
            errors[graph, aligned_choice],
            strict=True,
        ):
            rows.append(
                dict(
                    graph=len(rows),
                    **dict(
                        zip(
                            ("oracle", "probability", "original_energy", "aligned_energy"),
                            map(int, values),
                            strict=True,
                        )
                    ),
                )
            )
    write_csv(args.output / "verification_graphs.csv", rows)
    stats = []
    for key in ("oracle", "probability", "original_energy", "aligned_energy"):
        values = np.array([r[key] for r in rows])
        gaps = values - np.array([r["oracle"] for r in rows])
        stats.append(
            dict(
                method=key,
                graphs=len(rows),
                exact_count=int((values == 0).sum()),
                mean_errors=float(values.mean()),
                mean_oracle_gap=float(gaps.mean()),
            )
        )
    write_csv(args.output / "verification.csv", stats)
    return stats


def fit(args, module, data, manager):
    train_data = Indexed(data.splits["train"])
    val_data = Indexed(data.splits["val"])
    generator = torch.Generator().manual_seed(args.seed + 4)
    train = DataLoader(
        train_data,
        batch_size=data.cfg["batch_size"],
        shuffle=True,
        generator=generator,
        num_workers=data.cfg["num_workers"],
    )
    val = DataLoader(val_data, batch_size=data.cfg["batch_size"])
    checkpoint = ModelCheckpoint(dirpath=args.output / "checkpoints", monitor="val_ce", mode="min")
    trainer = pl.Trainer(
        accelerator=manager.accelerator,
        devices=1,
        precision="32-true",
        max_epochs=args.epochs,
        inference_mode=False,
        enable_model_summary=False,
        gradient_clip_val=1.0,
        callbacks=[checkpoint],
        logger=CSVLogger(args.output),
        log_every_n_steps=1 if args.smoke else 25,
    )

    class AdvanceEpoch(pl.Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            train_data.dataset.epoch = trainer.current_epoch + 1

    trainer.callbacks.append(AdvanceEpoch())
    trainer.fit(module, train, val)
    copyfile(checkpoint.best_model_path, args.output / "selected.ckpt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("sweep", "overfit", "train", "evaluate", "verify"))
    parser.add_argument("--ebt", type=Path, required=True)
    parser.add_argument("--direct", type=Path)
    parser.add_argument("--aligned", type=Path)
    parser.add_argument(
        "--control-aligned", type=Path, help="Same-budget A0 control for verification"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("cpu", "mps", "cuda", "auto"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--profile", choices=PROFILES, default="A0")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument(
        "--overfit-width", type=int, help="Override the backbone width for overfit only"
    )
    parser.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
    parser.add_argument("--budgets", type=int, nargs="+")
    parser.add_argument(
        "--initializations",
        nargs="+",
        default=("gaussian", "warm"),
        choices=("gaussian", "official", "warm", "marginal"),
    )
    parser.add_argument("--set", dest="overrides", default="{}", help="JSON Dynamics overrides")
    parser.add_argument("--cutoff", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-oracle", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.command in {"sweep", "overfit", "train"} and args.split != "val":
        parser.error("Use validation for development and sweeps")
    if args.command in {"evaluate", "verify"} and not args.aligned:
        parser.error("--aligned is required")
    if args.command == "verify" and not args.direct:
        parser.error("Shared proposal evaluation requires --direct")
    if args.epochs < 1 or args.iterations < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Epochs, iterations and any sample limit must be positive")
    args.budgets = sorted(set(args.budgets or (STEPS if args.command == "sweep" else (0, 1, 2, 3))))
    if args.budgets[0] < 0:
        parser.error("Budgets must be nonnegative")
    overrides = json.loads(args.overrides)
    spec = replace(PROFILES[args.profile], **overrides)
    if any(not np.isfinite(a) or a <= 0 for a in args.alphas):
        parser.error("Sweep alphas must be finite and positive")
    if args.cutoff is not None and not np.isfinite(args.cutoff):
        parser.error("Use a finite threshold")
    if args.smoke and args.command == "sweep":
        args.budgets = [0, 1, 2, 3]
        args.alphas = [1]
    manager = DeviceManager({"accelerator": args.accelerator})
    print(f"{args.command} on {manager.accelerator}", flush=True)
    reference = load_reference(args.ebt, manager)
    if not reference.typed or reference.kind != "ebt":
        parser.error("--ebt must be a typed energy checkpoint")
    config = reference.config
    data_cfg = dict(config["data"], num_workers=0)
    if args.smoke:
        data_cfg.update(max_samples=64, batch_size=8)
        args.epochs = 1
        args.iterations = 3
    data = MolecularDataModule(data_cfg, args.seed)
    data.setup()
    direct = load_reference(args.direct, manager) if args.direct else None
    if direct is not None and (
        direct.kind != "baseline" or not direct.typed or direct.config["seed"] != args.seed
    ):
        parser.error("--direct must be a typed proposer trained on the same seed")
    if spec.initial == "warm" and direct is None:
        parser.error("Warm start requires --direct")
    cutoff = args.cutoff
    if cutoff is None:
        cutoff = threshold(direct, data, manager) if direct is not None else 0.0
    args.output.mkdir(parents=True, exist_ok=True)
    info = provenance(args, manager, dict(data=data_cfg, dynamics=asdict(spec)))
    write_json(args.output / "config.json", info)
    if args.command == "sweep":
        save_sweep(args, reference, data, direct, manager, cutoff, info)
        return
    if args.command in {"train", "overfit"}:
        pl.seed_everything(args.seed, workers=True)
        model_cfg = dict(config["model"], rwpe=config["rwpe"])
        if args.command == "overfit" and args.overfit_width:
            model_cfg.update(hidden_dim=args.overfit_width)
        if args.smoke and args.command == "overfit":
            model_cfg.update(hidden_dim=16, num_layers=1)
        training = dict(config["training"], init_std=config["refinement"]["init_std"])
        if args.command == "overfit":
            training["learning_rate"] = 0.003
        marginal = None
        if spec.initial == "marginal":
            marginal, counts = train_marginal(data.splits["train"])
            write_json(
                args.output / "marginal.json", dict(prior=marginal.tolist(), counts=counts.tolist())
            )
        module = AlignedModel(
            model_cfg,
            spec,
            args.seed,
            training,
            marginal,
            direct if spec.initial == "warm" else None,
            info,
        )
        if args.command == "overfit":
            result = overfit(module, data.splits["train"], manager, args.output, args.iterations)
            write_json(args.output / "run.json", info | {"final": result})
            return
        fit(args, module, data, manager)
        checkpoint = args.output / "selected.ckpt"
    else:
        checkpoint = args.aligned
    module = manager.move(load_aligned(checkpoint, direct))
    module.eval().requires_grad_(False)
    records = materialize(data, args.split, args.limit, manager, direct)
    if args.command == "verify":
        base_network = reference.model
        if args.control_aligned:
            base_network = manager.move(load_aligned(args.control_aligned, direct)).network
            base_network.eval().requires_grad_(False)
        stats = verify(args, records, base_network, module, cutoff)
        write_json(args.output / "run.json", info | {"summary": stats, "cutoff": cutoff})
        return
    effective = replace(module.spec, **overrides) if args.command == "evaluate" else module.spec
    budgets = sorted(set(args.budgets) | {effective.steps})
    eval_spec = replace(effective, steps=max(budgets))
    eval_alpha = None if args.command == "evaluate" and "alpha" in overrides else module.alpha
    eval_norm = module.norm if eval_spec.norm_state else None
    if eval_spec.norm_state and eval_norm is None:
        parser.error("RMSNorm requires a checkpoint trained with norm_state")
    metrics, per_graph = collect(
        records,
        module.network,
        eval_spec,
        budgets,
        args.seed + (1 if args.split == "val" else 2),
        cutoff,
        module.network.encoder.walk_length,
        alpha=eval_alpha,
        norm=eval_norm,
        marginal=module.marginal,
        init_std=module.optimization["init_std"],
    )
    write_csv(args.output / "trajectory.csv", metrics)
    write_csv(args.output / "graphs.csv", per_graph)
    write_json(
        args.output / "run.json",
        info
        | {
            "cutoff": cutoff,
            "selected": str(checkpoint),
            "evaluation_dynamics": asdict(eval_spec),
        },
    )


if __name__ == "__main__":
    main()
