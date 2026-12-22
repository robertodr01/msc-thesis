"""Train a direct typed proposer and evaluate EBT refinement and candidate selection."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from graph_ebt_rwpe.completion import exact_match_threshold, graph_metrics
from graph_ebt_rwpe.data import MolecularDataModule
from graph_ebt_rwpe.experiment import TrainingEpoch, model_inputs, write_csv, write_json
from graph_ebt_rwpe.lightning_module import LinkPrediction
from graph_ebt_rwpe.refinement import Candidate
from graph_ebt_rwpe.reranking import select_proposals
from graph_ebt_rwpe.utils.device import DeviceManager


def fit_direct(config, data, manager, output):
    pl.seed_everything(config["seed"], workers=True)
    module = LinkPrediction(config, "baseline")
    best = ModelCheckpoint(dirpath=output / "checkpoints", monitor="val_ce", mode="min")
    trainer = pl.Trainer(
        accelerator=manager.accelerator,
        devices=1,
        precision="32-true",
        max_epochs=config["training"]["max_epochs"],
        inference_mode=False,
        gradient_clip_val=config["training"]["gradient_clip_val"],
        callbacks=[best, TrainingEpoch()],
        logger=CSVLogger(output),
        enable_model_summary=False,
    )
    trainer.fit(module, datamodule=data)
    return LinkPrediction.load_from_checkpoint(best.best_model_path, map_location="cpu")


@torch.no_grad()
def threshold(direct, data, manager):
    logits, targets, masks = [], [], []
    for batch in data.val_dataloader():
        inputs = model_inputs(batch, manager)
        c = Candidate(*inputs[1:])
        logits.append(direct.predict_edges(*inputs).cpu().numpy())
        targets.append(batch["target"][:, c.i.cpu(), c.j.cpu()].numpy())
        masks.append(c.mask.cpu().numpy())
    return exact_match_threshold(*(np.concatenate(v) for v in (logits, targets, masks)))


@torch.no_grad()
def compare(direct, ebt, loader, manager, cutoff, *, split="validation"):
    seed = ebt.config["seed"]
    settings = ebt.config["refinement"]
    gaussian_rng = torch.Generator().manual_seed(seed + (1 if split == "validation" else 2))
    pool_rng = torch.Generator().manual_seed(seed + 500_000)
    rows = []
    offset = 0
    for batch in loader:
        inputs = model_inputs(batch, manager)
        candidate = Candidate(*inputs[1:])
        initial = candidate.initialize(settings["init_std"], gaussian_rng)
        proposal = direct.predict_edges(*inputs)
        warm = ebt.predict_edges(*inputs, initial=proposal)
        cold = ebt.predict_edges(*inputs, initial=initial)
        x, context, nodes = inputs
        warm_energy_change = (
            ebt.model(x, context, candidate.adjacency(warm), nodes)
            - ebt.model(x, context, candidate.adjacency(proposal), nodes)
        ).cpu()
        pool, energy, probability = select_proposals(
            ebt.model, inputs, candidate, proposal, cutoff, 8, 4.0, pool_rng
        )
        target = batch["target"][:, candidate.i.cpu(), candidate.j.cpu()]
        mask = candidate.mask.cpu()
        values = {
            label: graph_metrics(z.cpu().numpy(), target.numpy(), mask.numpy(), cutoff)[0]
            for label, z in (("direct", proposal), ("warm", warm), ("cold", cold))
        }
        errors = ((pool != target[..., None]) & mask[..., None]).sum(1)
        oracle = errors.min(dim=-1).values
        connectivity = (((pool > 0) != (target[..., None] > 0)) & mask[..., None]).sum(1)
        for index in range(len(proposal)):
            row = dict(graph=offset + index)
            for label, metrics in values.items():
                for key in (
                    "errors",
                    "exact_match",
                    "connectivity_exact_match",
                    "mrr",
                    "task_loss",
                ):
                    row[f"{label}_{key}"] = metrics[key][index].item()
            row.update(
                probability_errors=int(errors[index, probability[index]]),
                energy_errors=int(errors[index, energy[index]]),
                oracle_errors=int(oracle[index]),
                connectivity_oracle_exact=bool((connectivity[index] == 0).any()),
                warm_energy_change=float(warm_energy_change[index]),
                unique_proposals=int(pool[index, mask[index]].unique(dim=1).shape[1]),
            )
            rows.append(row)
        offset += len(proposal)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ebt", type=Path, required=True)
    parser.add_argument("--direct", type=Path, help="Reuse a proposer checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("cpu", "mps", "cuda", "auto"), default="auto")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cutoff", type=float, help="Reuse a frozen validation presence cutoff")
    args = parser.parse_args()
    manager = DeviceManager({"accelerator": args.accelerator})
    ebt = LinkPrediction.load_from_checkpoint(args.ebt, map_location="cpu")
    if not ebt.typed or ebt.kind != "ebt":
        parser.error("--ebt requires a typed energy checkpoint")
    config = deepcopy(ebt.config)
    config["rwpe"].update(mode="context", detach=False)
    config.pop("ranking", None)
    config["data"]["num_workers"] = 0
    if args.smoke:
        config["data"].update(max_samples=40, batch_size=8)
        config["training"]["max_epochs"] = 1
    data = MolecularDataModule(config["data"], config["seed"])
    data.setup()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.direct:
        direct = LinkPrediction.load_from_checkpoint(args.direct, map_location="cpu")
        if direct.kind != "baseline" or direct.config != config:
            parser.error("--direct must match the proposer configuration and seed")
    else:
        direct = fit_direct(config, data, manager, args.output)
    direct, ebt = (manager.move(m).eval().requires_grad_(False) for m in (direct, ebt))
    cutoff = threshold(direct, data, manager) if args.cutoff is None else args.cutoff
    loader = data.val_dataloader() if args.split == "validation" else data.test_dataloader()
    rows = compare(direct, ebt, loader, manager, cutoff, split=args.split)
    write_csv(args.output / "graphs.csv", rows)
    summary = {}
    oracle = np.array([r["oracle_errors"] for r in rows])
    for method in ("direct", "warm", "cold", "probability", "energy", "oracle"):
        errors = np.array([r[f"{method}_errors"] for r in rows])
        result = dict(mean_errors=float(errors.mean()), exact_count=int((errors == 0).sum()))
        if method in {"probability", "energy"}:
            result["mean_oracle_gap"] = float((errors - oracle).mean())
        if method in {"direct", "warm", "cold"}:
            for metric in ("mrr", "task_loss", "connectivity_exact_match"):
                result[metric] = float(np.nanmean([r[f"{method}_{metric}"] for r in rows]))
        summary[method] = result
    delta = np.array([r["warm_errors"] - r["direct_errors"] for r in rows])
    selection = np.array([r["energy_errors"] - r["probability_errors"] for r in rows])
    lower_energy = np.array([r["warm_energy_change"] < 0 for r in rows])
    result = dict(
        warm_energy_decreases=int(lower_energy.sum()),
        warm_fewer_errors_given_lower_energy=int((lower_energy & (delta < 0)).sum()),
        warm_more_errors_given_lower_energy=int((lower_energy & (delta > 0)).sum()),
        connectivity_oracle_exact_count=sum(r["connectivity_oracle_exact"] for r in rows),
        split=args.split,
        backend=manager.accelerator,
        seed=config["seed"],
        graphs=len(rows),
        cutoff=cutoff,
        methods=summary,
        warm_vs_direct=[int((delta < 0).sum()), int((delta == 0).sum()), int((delta > 0).sum())],
        energy_vs_probability=[
            int((selection < 0).sum()),
            int((selection == 0).sum()),
            int((selection > 0).sum()),
        ],
        mean_unique_proposals=float(np.mean([r["unique_proposals"] for r in rows])),
    )
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
