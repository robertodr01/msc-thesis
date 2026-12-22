"""Measure coverage and energy-based selection on a shared pool of typed proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from graph_ebt_rwpe.data import BOND_CLASSES, MolecularDataModule
from graph_ebt_rwpe.experiment import model_inputs, write_csv
from graph_ebt_rwpe.lightning_module import LinkPrediction
from graph_ebt_rwpe.refinement import Candidate
from graph_ebt_rwpe.utils.device import DeviceManager


def proposals(logits, threshold, size, rng):
    """Include the threshold decode, joint MAP, and sampled completions."""
    bond_logits = logits[..., 1:]
    presence = bond_logits.logsumexp(-1) - logits[..., 0] - threshold
    log_probs = torch.cat(
        (
            F.logsigmoid(-presence)[..., None],
            F.logsigmoid(presence)[..., None] + F.log_softmax(bond_logits, dim=-1),
        ),
        dim=-1,
    )
    threshold_decode = torch.where(presence >= 0, bond_logits.argmax(-1) + 1, 0)
    draws = torch.multinomial(
        log_probs.exp().flatten(0, 1), size - 2, replacement=True, generator=rng
    ).reshape(*presence.shape, size - 2)
    return torch.cat(
        (threshold_decode[..., None], log_probs.argmax(-1)[..., None], draws), dim=-1
    ), log_probs


@torch.no_grad()
def select_proposals(model, inputs, candidate, logits, cutoff, pool_size, confidence, rng):
    pool, log_probs = proposals(logits.cpu(), cutoff, pool_size, rng)
    log_scores = (log_probs.gather(-1, pool) * candidate.mask.cpu()[..., None]).sum(1)
    energies = []
    x, context, nodes = inputs
    for classes in pool.unbind(-1):
        fixed = (2 * F.one_hot(classes, BOND_CLASSES) - 1).to(device=x.device, dtype=x.dtype)
        energies.append(model(x, context, candidate.adjacency(fixed * confidence), nodes).cpu())
    return pool, torch.stack(energies, dim=-1).argmin(-1), log_scores.argmax(-1)


@torch.no_grad()
def evaluate(path, manager, pool_size, confidence):
    metadata = json.loads((path / "run.json").read_text())
    if not metadata["typed"] or metadata.get("split", "test") != "test":
        raise ValueError(f"{path} must contain a typed test run")
    cutoff = json.loads((path / "threshold.json").read_text())["presence_logit"]
    module = manager.move(
        LinkPrediction.load_from_checkpoint(path / metadata["checkpoint"], map_location="cpu")
    ).eval()
    seed = module.config["seed"]
    data = MolecularDataModule(dict(module.config["data"], num_workers=0), seed)
    data.setup()
    rng = torch.Generator().manual_seed(seed + 500_000)
    rows = []
    step = module.config["refinement"]["train_steps"]
    with np.load(path / "diagnostics.npz") as archive:
        logits = torch.from_numpy(archive[f"logits_{step}"])
        targets = torch.from_numpy(archive[f"target_{step}"])
        masks = torch.from_numpy(archive[f"mask_{step}"])
    offset = 0
    for batch in data.test_dataloader():
        x, context, nodes = model_inputs(batch, manager)
        candidate = Candidate(context, nodes)
        stop = offset + len(x)
        mask = candidate.mask.cpu()
        if not torch.equal(mask, masks[offset:stop]):
            raise ValueError("Archived and reconstructed test masks differ")
        pool, energy_choice, probability_choice = select_proposals(
            module.model,
            (x, context, nodes),
            candidate,
            logits[offset:stop],
            cutoff,
            pool_size,
            confidence,
            rng,
        )
        # Read labels only after both selectors have chosen from the shared pool.
        target = batch["target"][:, candidate.i.cpu(), candidate.j.cpu()]
        if not torch.equal(target, targets[offset:stop]):
            raise ValueError("Archived and reconstructed test targets differ")
        errors = ((pool != target[..., None]) & mask[..., None]).sum(1)
        connectivity = (((pool > 0) != (target[..., None] > 0)) & mask[..., None]).sum(1)
        oracle = errors.min(dim=-1).values
        for index in range(len(x)):
            e, p = energy_choice[index], probability_choice[index]
            rows.append(
                dict(
                    seed=seed,
                    graph=offset + index,
                    unique_proposals=int(pool[index, mask[index]].unique(dim=1).shape[1]),
                    threshold_errors=int(errors[index, 0]),
                    probability_errors=int(errors[index, p]),
                    energy_errors=int(errors[index, e]),
                    oracle_errors=int(oracle[index]),
                    connectivity_oracle_exact=bool((connectivity[index] == 0).any()),
                )
            )
        offset = stop
    if offset != len(logits):
        raise ValueError("Archived and reconstructed test sizes differ")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--accelerator", default="cpu")
    parser.add_argument("--pool-size", default=8, type=int)
    parser.add_argument("--confidence", default=4.0, type=float)
    args = parser.parse_args()
    if args.pool_size < 3 or not np.isfinite(args.confidence) or args.confidence <= 0:
        parser.error("Use at least three proposals and positive finite confidence")
    manager = DeviceManager({"accelerator": args.accelerator})
    rows = []
    for path in args.runs:
        print(f"Scoring {path.name} on {manager.accelerator}", flush=True)
        rows.extend(evaluate(path, manager, args.pool_size, args.confidence))
    summaries = []
    for seed in (*sorted({r["seed"] for r in rows}), "all"):
        group = [r for r in rows if seed == "all" or r["seed"] == seed]
        for method in ("threshold", "probability", "energy", "oracle"):
            errors = np.array([r[f"{method}_errors"] for r in group])
            gap = errors - np.array([r["oracle_errors"] for r in group])
            summaries.append(
                dict(
                    seed=seed,
                    method=method,
                    backend=manager.accelerator,
                    pool_size=args.pool_size,
                    confidence=args.confidence,
                    graphs=len(group),
                    exact_count=int((errors == 0).sum()),
                    mean_errors=float(errors.mean()),
                    mean_oracle_gap=float(gap.mean()),
                    mean_unique_proposals=float(np.mean([r["unique_proposals"] for r in group])),
                    connectivity_oracle_exact_count=sum(
                        r["connectivity_oracle_exact"] for r in group
                    ),
                )
            )
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "reranking_graphs.csv", rows)
    write_csv(args.output / "reranking_summary.csv", summaries)


if __name__ == "__main__":
    main()
