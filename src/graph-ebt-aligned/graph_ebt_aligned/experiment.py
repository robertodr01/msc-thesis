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
from time import perf_counter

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
from torch.utils.data import DataLoader, RandomSampler, Subset
from tqdm.auto import tqdm

from graph_ebt_aligned import OFFICIAL_COMMIT
from graph_ebt_aligned.dynamics import (
    PROFILES,
    S2_PROFILES,
    TypedCandidate,
    initialize,
    refine,
    train_marginal,
)
from graph_ebt_aligned.metrics import analyze
from graph_ebt_aligned.training import (
    AlignedModel,
    Indexed,
    load_aligned,
    overfit,
    read_aligned_checkpoint,
)
from graph_ebt_aligned.verification import gaussian_verification

STEPS = (0, 1, 2, 3, 4, 8, 16, 32)
SPARSE_ARMS = {
    f"B{i}": value
    for i, value in enumerate(
        (
            ("gaussian", "ce"),
            ("marginal", "ce"),
            ("gaussian", "balanced"),
            ("marginal", "balanced"),
            ("gaussian", "factorized"),
            ("marginal", "factorized"),
        )
    )
}
ALPHAS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10)
MODES = ("logit_gradient", "official_ebt_gradient")


def load_reference(path, manager):
    return (
        manager.move(LinkPrediction.load_from_checkpoint(path, map_location="cpu"))
        .eval()
        .requires_grad_(False)
    )


def provenance(args, manager, config):
    paths = [
        args.ebt,
        args.direct,
        args.aligned,
        args.control_aligned,
        getattr(args, "resume", None),
    ]
    fingerprint = hashlib.sha256()
    package_paths = (
        Path(__file__).parent,
        Path(__file__).resolve().parents[2] / "graph-ebt-rwpe" / "graph_ebt_rwpe",
    )
    edge_source = (
        Path(__file__).resolve().parents[2] / "graph-ebt-edge-aware" / "graph_ebt_edge_aware"
    )
    for base in (*package_paths, edge_source):
        for path in sorted(base.rglob("*.py")):
            fingerprint.update(str(path.relative_to(base)).encode())
            fingerprint.update(path.read_bytes())
    return dict(
        official_commit=OFFICIAL_COMMIT,
        digress_commit="bdfa10cdedc9e274c755ac17dc42d633ea8f5909",
        local_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        local_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
        local_source_sha256=fingerprint.hexdigest(),
        checkpoints={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths if path
        },
        device=manager.metadata() | {"torch_version": str(torch.__version__)},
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
    for inputs, candidate, proposal, target in tqdm(records, desc="Refinement"):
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
    train_data = Indexed(data.splits["train"], fixed=getattr(args, "fixed_corruption", False))
    val_data = Indexed(data.splits["val"])
    generator = torch.Generator().manual_seed(args.seed + 4)
    s2 = getattr(args, "s2", False)
    sampler = RandomSampler(train_data, generator=generator) if s2 else None
    train = DataLoader(
        train_data,
        batch_size=data.cfg["batch_size"],
        shuffle=not s2,
        sampler=sampler,
        generator=torch.Generator().manual_seed(args.seed) if s2 else generator,
        num_workers=data.cfg["num_workers"],
    )
    val = DataLoader(val_data, batch_size=data.cfg["batch_size"])
    checkpoint = ModelCheckpoint(
        dirpath=args.output / "checkpoints",
        monitor="val_ce",
        mode="min",
        save_last=True,
        save_top_k=-1 if getattr(args, "s2", False) else 1,
    )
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
        def on_train_epoch_start(self, trainer, pl_module):
            if getattr(args, "s2", False):
                generator.manual_seed(args.seed + 4 + trainer.current_epoch)
            train_data.dataset.epoch = trainer.current_epoch

        def on_train_epoch_end(self, trainer, pl_module):
            train_data.dataset.epoch = trainer.current_epoch + 1

    trainer.callbacks.append(AdvanceEpoch())
    start = perf_counter()
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        trainer.fit(module, train, val, ckpt_path=getattr(args, "resume", None), weights_only=True)
    write_json(
        args.output / "training_cost.json",
        dict(seconds=perf_counter() - start, optimizer_steps=trainer.global_step),
    )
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
    parser.add_argument("--s2", action="store_true", help="Use the cumulative S2 ablations")
    parser.add_argument("--fixed-corruption", action="store_true")
    parser.add_argument("--sparse-arm", choices=SPARSE_ARMS)
    parser.add_argument("--replay-arm", choices=("R0", "R1", "R2", "R3"))
    parser.add_argument("--positive-weight", type=float, default=0.5)
    parser.add_argument("--type-weight", type=float, default=1.0)
    parser.add_argument("--edge-arm", choices=("E0", "E1", "E2", "E3", "E4", "E5"))
    parser.add_argument("--edge-features", nargs="*", default=())
    parser.add_argument("--edge-width", type=int)
    parser.add_argument("--edge-rwpe", choices=("candidate", "context", "detached", "none"))
    parser.add_argument("--last-evaluation", action="store_true")
    parser.add_argument("--overfit-graphs", type=int, choices=(1, 32, 64))
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--stochastic", action="store_true")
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
    parser.add_argument(
        "--oracle-ce", action="store_true", help="Separate diagnostic CE trajectory"
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (args.command in {"sweep", "overfit", "train"} or args.s2) and args.split != "val":
        parser.error("Use validation for development and sweeps")
    if args.command in {"evaluate", "verify"} and not args.aligned:
        parser.error("--aligned is required")
    if args.command == "verify" and not args.direct and not args.s2:
        parser.error("Shared proposal evaluation requires --direct")
    if args.epochs < 1 or args.iterations < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Epochs, iterations and any sample limit must be positive")
    args.budgets = sorted(
        set(args.budgets or (STEPS if args.command == "sweep" or args.s2 else (0, 1, 2, 3)))
    )
    if args.budgets[0] < 0:
        parser.error("Budgets must be nonnegative")
    overrides = json.loads(args.overrides)
    profiles = S2_PROFILES if args.s2 else PROFILES
    if args.profile not in profiles:
        parser.error("Unknown profile for the selected study")
    spec = replace(profiles[args.profile], **overrides)
    objective = "ce"
    if args.sparse_arm and args.replay_arm:
        parser.error("Choose either a loss/initialization ablation or a replay ablation")
    if args.sparse_arm or args.replay_arm:
        if (
            not args.s2
            or (args.command != "train" and not (args.edge_arm and args.command == "overfit"))
            or args.profile not in {"A5", "A6"}
        ):
            parser.error("Sparse and replay ablations require S2 training with A5 or A6")
        if (
            not 0 <= args.positive_weight <= 1
            or not np.isfinite(args.type_weight)
            or args.type_weight < 0
        ):
            parser.error("Invalid loss weights")
        args.last_evaluation = True
    if args.sparse_arm:
        initial, objective = SPARSE_ARMS[args.sparse_arm]
        if "initial" in overrides:
            parser.error("The sparse arm specifies the initialization")
        spec = replace(spec, initial=initial)
    if args.replay_arm:
        if "replay_probability" in overrides or args.fixed_corruption:
            parser.error("The replay arm specifies replay probability and corruption policy")
        args.fixed_corruption = args.replay_arm in {"R0", "R1"}
        spec = replace(spec, replay_probability=0.5 if args.replay_arm in {"R1", "R3"} else 0.0)
    edge_options = {}
    if args.edge_arm:
        if not (args.s2 and args.profile == "A6" and args.command in {"train", "overfit"}):
            parser.error("Edge arms require S2 A6 training or overfitting")
        if args.direct or args.fine_tune or spec.initial != "gaussian":
            parser.error("Edge arms use autonomous Gaussian initialization and train from scratch")
        args.last_evaluation = True
        if args.edge_arm != "E0":
            edge_options = dict(
                backbone="edge",
                aggregation="all" if args.edge_arm == "E1" else "unknown",
                features=tuple(args.edge_features),
            )
            if args.edge_width is not None:
                edge_options["hidden_dim"] = args.edge_width
        if args.edge_arm in {"E3", "E4"}:
            spec = replace(spec, alpha_scope="pair")
        if args.edge_arm == "E4":
            spec = replace(
                spec,
                norm_state=overrides.get("norm_state", False),
                energy_temperature=overrides.get("energy_temperature", 0.0),
            )
        if args.edge_rwpe:
            edge_options["rwpe"] = dict(
                mode="candidate" if args.edge_rwpe == "detached" else args.edge_rwpe,
                detach=args.edge_rwpe == "detached",
                walk_length=8,
            )
        if args.edge_arm == "E5":
            spec = replace(spec, mode="logit_gradient")
    if args.warmup_steps is not None and args.warmup_steps < 0:
        parser.error("Warmup must be nonnegative")
    if args.command in {"train", "overfit"} and spec.steps == 0:
        parser.error("Training and validation require at least one refinement step")
    if args.resume and (args.command != "train" or args.fine_tune):
        parser.error("Resume applies to training and is distinct from fine-tuning")
    if args.s2 and args.output.exists() and not args.resume:
        parser.error("Use a new S2 output directory or explicitly resume")
    if args.s2 and args.command == "train" and args.cutoff is None:
        parser.error("Pass the existing validation cutoff with --cutoff")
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
        args.epochs = 2 if args.s2 else 1
        if args.s2 and not args.replay_arm:
            args.fixed_corruption = True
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
    info = provenance(
        args,
        manager,
        dict(
            data=data_cfg,
            dynamics=asdict(spec),
            cutoff=cutoff,
            precision="32-true",
            model=dict(config["model"], rwpe=config["rwpe"]) | edge_options,
            optimizer=dict(config["training"], warmup_steps=args.warmup_steps),
            objective=dict(
                mode=objective, positive_weight=args.positive_weight, type_weight=args.type_weight
            ),
        ),
    )
    if args.s2:
        print(f"FP32, seed {args.seed}, {len(data.splits['train'])} train graphs", flush=True)
        if args.command == "train":
            print(f"{args.profile}: {spec}", flush=True)
    manifest = "resume_config.json" if args.resume else "config.json"
    write_json(args.output / manifest, info)
    if args.command == "sweep":
        save_sweep(args, reference, data, direct, manager, cutoff, info)
        return
    if args.command in {"train", "overfit"}:
        pl.seed_everything(args.seed, workers=True)
        model_cfg = dict(config["model"], rwpe=config["rwpe"]) | edge_options
        if args.command == "overfit" and args.overfit_width:
            model_cfg.update(hidden_dim=args.overfit_width)
        if args.smoke and args.command == "overfit":
            model_cfg.update(hidden_dim=16, num_layers=1)
        training = dict(config["training"], init_std=config["refinement"]["init_std"])
        if args.warmup_steps is not None:
            training["warmup_steps"] = args.warmup_steps
        if args.sparse_arm:
            training.update(
                loss=objective, positive_weight=args.positive_weight, type_weight=args.type_weight
            )
        if args.replay_arm:
            training["separate_replay_rng"] = True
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
            if args.overfit_graphs:
                from graph_ebt_aligned.sparse_overfit import sparse_overfit

                result = sparse_overfit(
                    module,
                    data.splits["train"],
                    manager,
                    args.output,
                    args.iterations,
                    args.overfit_graphs,
                    cutoff,
                )
            else:
                result = overfit(
                    module, data.splits["train"], manager, args.output, args.iterations
                )
            write_json(args.output / "run.json", info | {"final": result})
            return
        if args.fine_tune:
            module.network.load_state_dict(reference.model.state_dict())
        if args.s2:
            module.trace_path = args.output / (
                "resume_trace.jsonl" if args.resume else "trace.jsonl"
            )
        if args.resume:
            saved = read_aligned_checkpoint(args.resume)
            saved_h = saved["hyper_parameters"]
            previous = saved_h["provenance"]
            if (
                previous["config"]["data"] != data_cfg
                or previous["arguments"].get("fixed_corruption", False) != args.fixed_corruption
            ):
                parser.error("Resume requires the original training cohort and corruption policy")
            if args.warmup_steps is not None and previous["arguments"]["epochs"] != args.epochs:
                parser.error("Resume with a scheduler requires the original planned epoch budget")
            saved_h["spec"].setdefault("alpha_scope", "graph")
            for key in ("model", "spec", "seed", "training"):
                if saved_h[key] != module.hparams[key]:
                    parser.error(f"Resume requires the original {key} configuration")
        fit(args, module, data, manager)
        checkpoint = args.output / (
            "checkpoints/last.ckpt" if args.last_evaluation else "selected.ckpt"
        )
    else:
        checkpoint = args.aligned
    module = manager.move(load_aligned(checkpoint, direct))
    module.eval().requires_grad_(False)
    records = materialize(data, args.split, args.limit, manager, direct)
    if args.command == "verify":
        if args.s2 and direct is None:
            stats, graphs = gaussian_verification(
                records, module, cutoff, args.seed + 500_000, module.spec.steps, args.stochastic
            )
            write_csv(args.output / "verification.csv", stats)
            write_csv(args.output / "verification_graphs.csv", graphs)
            write_json(
                args.output / "run.json",
                info
                | {"summary": stats, "cutoff": cutoff, "checkpoint_dynamics": asdict(module.spec)},
            )
            return
        base_network = reference.model
        if args.control_aligned:
            base_network = manager.move(load_aligned(args.control_aligned, direct)).network
            base_network.eval().requires_grad_(False)
        stats = verify(args, records, base_network, module, cutoff)
        write_json(args.output / "run.json", info | {"summary": stats, "cutoff": cutoff})
        return
    effective = replace(module.spec, **overrides) if args.command == "evaluate" else module.spec
    if args.s2:
        effective = replace(effective, noise_eval=effective.noise_eval if args.stochastic else 0)
    budgets = sorted(set(args.budgets) | {effective.steps})
    eval_spec = replace(effective, steps=max(budgets))
    eval_alpha = None if args.command == "evaluate" and "alpha" in overrides else module.alpha
    eval_norm = module.norm if eval_spec.norm_state else None
    if eval_spec.norm_state and eval_norm is None:
        parser.error("RMSNorm requires a checkpoint trained with norm_state")
    start = perf_counter()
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
    if args.oracle_ce:
        oracle_spec = replace(
            PROFILES["A0"],
            steps=max(budgets),
            alpha=effective.alpha if eval_alpha is None else float(eval_alpha.detach().cpu()),
            initial=effective.initial,
        )
        oracle_rows, oracle_graphs = collect(
            records,
            module.network,
            oracle_spec,
            budgets,
            args.seed + 1,
            cutoff,
            module.network.encoder.walk_length,
            oracle=True,
            marginal=module.marginal,
            init_std=module.optimization["init_std"],
        )
        write_csv(args.output / "oracle_ce_trajectory.csv", oracle_rows)
        write_csv(args.output / "oracle_ce_graphs.csv", oracle_graphs)
    write_json(
        args.output / "run.json",
        info
        | {
            "cutoff": cutoff,
            "selected": str(checkpoint),
            "evaluation_dynamics": asdict(eval_spec),
            "evaluation_seconds": perf_counter() - start,
        },
    )


if __name__ == "__main__":
    main()
