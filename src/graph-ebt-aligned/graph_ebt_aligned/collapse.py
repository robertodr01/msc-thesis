"""Matched warm/Gaussian fine-tuning and validation-only collapse diagnostics."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from graph_ebt_rwpe.completion import alignment, graph_metrics
from graph_ebt_rwpe.data import MolecularDataModule
from graph_ebt_rwpe.experiment import model_inputs, write_csv, write_json
from graph_ebt_rwpe.utils.device import DeviceManager
from lightning.pytorch.loggers import CSVLogger
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from graph_ebt_aligned.dynamics import PROFILES, TypedCandidate, initialize, refine
from graph_ebt_aligned.experiment import load_reference, provenance
from graph_ebt_aligned.training import AlignedModel, Indexed

EPOCHS = (0, 1, 5, 10, 20, 30, 50)
ARMS = ("warm", "gaussian")


def decode(z, cutoff):
    """Use the same presence cutoff and conditional bond type at every step."""
    presence = z[..., 1:].logsumexp(-1) - z[..., 0]
    return torch.where(presence >= cutoff, z[..., 1:].argmax(-1) + 1, 0)


def pair_transition(before, after, target, active):
    changes = before != after
    corrected = (before != target) & (after == target)
    spoiled = (before == target) & (after != target)
    return dict(changed=active & changes, corrected=active & corrected, spoiled=active & spoiled)


def graph_rows(history, target, mask, cutoff):
    """Return per-graph metrics, per-edge measures and path alignment at each state."""
    first = history[0].logits
    initial_class = decode(first, cutoff)
    initial_lp = first.log_softmax(-1)
    target_np = target.cpu().numpy()
    mask_np = mask.cpu().numpy()
    result = {}
    previous_class = initial_class
    previous_energy = history[0].energy
    for step, state in history.items():
        z = state.logits
        lp = z.log_softmax(-1)
        p = lp.exp()
        pred = decode(z, cutoff)
        delta = z - first
        kl = (initial_lp.exp() * (initial_lp - lp)).sum(-1).clamp_min(0)
        pair_ce = F.cross_entropy(z.transpose(1, 2), target, reduction="none")
        ce_gradient = (p - F.one_hot(target, z.shape[-1])) * mask[..., None]
        energy_gradient = state.grad_logit * mask[..., None]
        update = state.update * mask[..., None]
        pair_cosine = F.cosine_similarity(energy_gradient, ce_gradient, dim=-1)
        valid_cosine = (energy_gradient.norm(dim=-1) > 0) & (ce_gradient.norm(dim=-1) > 0)
        pair_metrics = dict(
            kl=kl,
            ce=pair_ce,
            grad_norm=energy_gradient.norm(dim=-1),
            probability_grad_norm=state.grad_probability.norm(dim=-1),
            update_norm=update.norm(dim=-1),
            logit_drift=delta.norm(dim=-1),
            gradient_ce_cosine=pair_cosine.masked_fill(~valid_cosine, torch.nan),
            **pair_transition(initial_class, pred, target, mask),
        )
        transition = pair_transition(previous_class, pred, target, mask)
        z_np = z.cpu().numpy()
        per_graph, _ = graph_metrics(z_np, target_np, mask_np, cutoff)
        _, cosine = alignment(energy_gradient.cpu().numpy(), ce_gradient.cpu().numpy())
        counts = mask.sum(-1).clamp_min(1)
        per_graph.update(
            initial_energy=history[0].energy.cpu().numpy(),
            energy=state.energy.cpu().numpy(),
            delta_energy=(state.energy - history[0].energy).cpu().numpy(),
            transition_energy=(state.energy - previous_energy).cpu().numpy(),
            unknown_pairs=mask.sum(-1).cpu().numpy(),
            gradient_norm=energy_gradient.flatten(1).norm(dim=1).cpu().numpy(),
            probability_gradient_norm=(state.grad_probability * mask[..., None])
            .flatten(1)
            .norm(dim=1)
            .cpu()
            .numpy(),
            gradient_ce_cosine=cosine,
            mean_kl=((kl * mask).sum(-1) / counts).cpu().numpy(),
            logit_drift=(delta * mask[..., None]).flatten(1).norm(dim=1).cpu().numpy(),
        )
        if step + 1 in history:
            per_graph["outgoing_update_norm"] = update.flatten(1).norm(dim=1).cpu().numpy()
        for key in ("changed", "corrected", "spoiled"):
            per_graph[f"{key}_from_initial"] = pair_metrics[key].sum(-1).cpu().numpy()
            per_graph[f"{key}_from_previous"] = transition[key].sum(-1).cpu().numpy()
        result[step] = per_graph, pair_metrics
        previous_class = pred
        previous_energy = state.energy
    return result


def accum_strata(totals, pair, membership, step, final_step):
    """Accumulate pooled masked-pair statistics without storing individual logits."""
    for name, mask in membership.items():
        row = totals[step, name]
        row["pair_count"] += int(mask.sum())
        for key, tensor in pair.items():
            if step == final_step and key == "update_norm":
                continue
            values = tensor[mask]
            valid = torch.isfinite(values)
            row[f"{key}_sum"] += float(values[valid].float().sum())
            row[f"{key}_count"] += int(valid.sum())


@torch.no_grad()
def evaluate(network, records, spec, cutoff, seed, *, initial, oracle=False):
    rng = torch.Generator().manual_seed(seed + 1)
    graph_table = []
    strata = defaultdict(lambda: defaultdict(float))
    offset = 0
    for inputs, candidate, direct, target in records:
        z = initialize(candidate, rng, method=initial, warm=direct)
        _, history = refine(
            network,
            inputs,
            z,
            spec,
            rng=rng,
            diagnostics=True,
            oracle_target=target if oracle else None,
        )
        mask = candidate.mask
        initial_correct = decode(z, cutoff) == target
        confidence = direct.softmax(-1).amax(-1)
        membership = {}
        for correct, correctness in ((True, "initially_correct"), (False, "initially_wrong")):
            matches = mask & (initial_correct == correct)
            for name, bin_mask in (
                ("low", confidence < 0.6),
                ("mid", (confidence >= 0.6) & (confidence < 0.9)),
                ("high", confidence >= 0.9),
            ):
                membership[f"{correctness}_{name}"] = matches & bin_mask
        for step, (metrics, pair) in graph_rows(history, target, mask, cutoff).items():
            baseline = ((decode(z, cutoff) != target) & mask).sum(-1).cpu().numpy()
            metrics["error_delta_from_initial"] = metrics["errors"] - baseline
            for index in range(len(target)):
                graph_table.append(
                    dict(
                        step=step,
                        graph=offset + index,
                        **{
                            key: v[index].item() if np.isfinite(v[index]) else None
                            for key, v in metrics.items()
                        },
                    )
                )
            accum_strata(strata, pair, membership, step, spec.steps)
        offset += len(target)
    pair_table = []
    for (step, name), sums in sorted(strata.items()):
        row = dict(step=step, stratum=name, pair_count=int(sums["pair_count"]))
        for key in sorted(k[:-4] for k in sums if k.endswith("_sum")):
            count = sums[f"{key}_count"]
            total = sums[f"{key}_sum"]
            if key in {"changed", "corrected", "spoiled"}:
                row[f"{key}_pairs"] = int(total)
            row[f"mean_{key}"] = total / count if count else None
        pair_table.append(row)
    summary = []
    for step in range(spec.steps + 1):
        rows = [r for r in graph_table if r["step"] == step]
        means = {}
        for key in rows[0].keys() - {"step", "graph"}:
            values = [r[key] for r in rows if r[key] is not None]
            means[key] = float(np.mean(values)) if values else None
        ce_sum = sum(r["task_loss"] * r["unknown_pairs"] for r in rows)
        means["masked_ce"] = ce_sum / max(sum(r["unknown_pairs"] for r in rows), 1)
        increments = np.array([r["error_delta_from_initial"] for r in rows])
        down = np.array([r["delta_energy"] < 0 for r in rows])
        summary.append(
            dict(
                step=step,
                graphs=len(rows),
                **means,
                improved_graphs=int((increments < 0).sum()),
                unchanged_graphs=int((increments == 0).sum()),
                worsened_graphs=int((increments > 0).sum()),
                energy_decrease_graphs=int(down.sum()),
                worsened_given_lower_energy=int((down & (increments > 0)).sum()),
            )
        )
    return summary, graph_table, pair_table


@torch.no_grad()
def validation_records(data, manager, proposer):
    records = []
    for batch in data.val_dataloader():
        inputs = model_inputs(batch, manager)
        c = TypedCandidate(*inputs[1:])
        direct = proposer.predict_edges(*inputs).detach()
        targets = manager.move(batch["target"])[:, c.i, c.j]
        records.append((inputs, c, direct, targets))
    return records


class Milestones(pl.Callback):
    def __init__(self, path, records, cutoff, epochs, seed):
        self.path, self.records, self.cutoff, self.epochs, self.seed = (
            path,
            records,
            cutoff,
            epochs,
            seed,
        )

    def save(self, trainer, module, epoch):
        if epoch not in self.epochs:
            return
        path = self.path / f"epoch-{epoch:02d}"
        path.mkdir()
        trainer.save_checkpoint(path / "model.ckpt")
        module.eval()
        self.evaluate_milestone(module, epoch, path)
        module.train()

    def evaluate_milestone(self, module, epoch, path):
        for initial in tqdm(ARMS, desc=f"{self.path.name} epoch {epoch} validation"):
            summary, graphs, pairs = evaluate(
                module.network,
                self.records,
                module.spec,
                self.cutoff,
                self.seed,
                initial=initial,
            )
            write_csv(path / f"{initial}_summary.csv", summary)
            write_csv(path / f"{initial}_graphs.csv", graphs)
            write_csv(path / f"{initial}_strata.csv", pairs)

    def on_fit_start(self, trainer, pl_module):
        self.save(trainer, pl_module, 0)

    def on_train_epoch_end(self, trainer, pl_module):
        self.save(trainer, pl_module, trainer.current_epoch + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ebt", required=True, type=Path)
    parser.add_argument("--direct", required=True, type=Path)
    parser.add_argument("--cutoff", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--accelerator", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--arm", choices=("both", *ARMS), default="both")
    parser.add_argument("--start-from", choices=("original", "pilot-seed"), default="original")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or not np.isfinite(args.cutoff):
        parser.error("Use a positive epoch count and a finite fixed cutoff")
    manager = DeviceManager({"accelerator": args.accelerator})
    reference = load_reference(args.ebt, manager)
    proposer = load_reference(args.direct, manager)
    seed = reference.config["seed"]
    if (
        seed != 42
        or not reference.typed
        or reference.kind != "ebt"
        or not proposer.typed
        or proposer.kind != "baseline"
        or proposer.config["seed"] != seed
    ):
        parser.error("Use the seed 42 typed EBT and typed direct checkpoints")
    cfg = dict(reference.config["data"], num_workers=0)
    if args.smoke:
        cfg.update(max_samples=64, batch_size=8)
        args.epochs = 1
    model_cfg = dict(reference.config["model"], rwpe=reference.config["rwpe"])
    settings = dict(
        reference.config["training"],
        init_std=reference.config["refinement"]["init_std"],
    )
    spec = replace(
        PROFILES["A0"],
        alpha=reference.config["refinement"]["step_size"],
        steps=reference.config["refinement"]["train_steps"],
    )
    if spec.steps != 3:
        parser.error("Reference must use three steps")
    args.output.mkdir(parents=True, exist_ok=False)
    args.aligned = args.control_aligned = None
    info = provenance(
        args, manager, dict(data=cfg, model=model_cfg, dynamics=asdict(spec), training=settings)
    )
    write_json(args.output / "config.json", info)
    print(f"Fine-tuning on {manager.accelerator}, seed {seed}, FP32", flush=True)
    data = MolecularDataModule(cfg, seed)
    data.setup()
    records = validation_records(data, manager, proposer)
    benchmark = args.output / "reference"
    benchmark.mkdir()
    for initial in tqdm(ARMS, desc="Original and CE oracle validation"):
        for oracle in (False, True):
            summary, graphs, pairs = evaluate(
                reference.model,
                records,
                spec,
                args.cutoff,
                seed,
                initial=initial,
                oracle=oracle,
            )
            label = f"{'oracle' if oracle else 'original'}_{initial}"
            write_csv(benchmark / f"{label}_summary.csv", summary)
            write_csv(benchmark / f"{label}_graphs.csv", graphs)
            write_csv(benchmark / f"{label}_strata.csv", pairs)
    milestones = {epoch for epoch in EPOCHS if epoch <= args.epochs} | {args.epochs}
    arms = ARMS if args.arm == "both" else (args.arm,)
    for arm in arms:
        print(f"Training {arm} initialization for {args.epochs} epochs", flush=True)
        path = args.output / arm
        path.mkdir()
        pl.seed_everything(seed, workers=True)
        module = AlignedModel(
            model_cfg,
            replace(spec, initial=arm),
            seed,
            settings,
            proposer=proposer if arm == "warm" else None,
            provenance=info,
        )
        if args.start_from == "original":
            module.network.load_state_dict(reference.model.state_dict())
        loader = DataLoader(
            Indexed(data.splits["train"]),
            batch_size=cfg["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(seed + 4),
        )
        val = data.val_dataloader()

        class CorruptionEpoch(pl.Callback):
            def on_train_epoch_start(self, trainer, pl_module):
                data.splits["train"].epoch = trainer.current_epoch

        trainer = pl.Trainer(
            accelerator=manager.accelerator,
            devices=1,
            precision="32-true",
            inference_mode=False,
            max_epochs=args.epochs,
            enable_model_summary=False,
            gradient_clip_val=settings["gradient_clip_val"],
            enable_checkpointing=False,
            callbacks=[CorruptionEpoch(), Milestones(path, records, args.cutoff, milestones, seed)],
            logger=CSVLogger(path),
            log_every_n_steps=10,
        )
        trainer.fit(module, loader, val)
    write_json(
        args.output / "run.json", info | {"arms": list(arms), "milestones": sorted(milestones)}
    )


if __name__ == "__main__":
    main()
