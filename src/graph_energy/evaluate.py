"""Evaluate saved checkpoints on the held-out test split."""

import lightning.pytorch as pl
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score

from graph_energy.data.loaders import loader
from graph_energy.edits import candidates, reconstruction_deltas
from graph_energy.models.edit_model import EditModel
from graph_energy.refinement import evaluate_analytical


def first_edit_metrics(exact, scores, mask):
    """Return per-graph regret and improvement flags for valid candidates."""
    exact, scores, mask = (value.flatten(1) for value in (exact, scores, mask))
    exact, scores, mask = (value[mask.any(dim=1)] for value in (exact, scores, mask))
    winner = scores.masked_fill(~mask, torch.inf).argmin(dim=1, keepdim=True)
    chosen = exact.gather(1, winner).squeeze(1)
    best = exact.masked_fill(~mask, torch.inf).min(dim=1).values
    return chosen - best, best < 0, chosen < 0


def evaluate(args, manager):
    pl.seed_everything(args.seed)
    analytical = args.objective == "analytical"
    for name in ("analytical",) if analytical else ("delta", "direct"):
        path = args.output / f"{name}.ckpt"
        model = manager.move(EditModel.load_from_checkpoint(path, map_location="cpu")).eval()
        if analytical:
            path = args.output / "refinement_diagnostics.csv"
            print(
                evaluate_analytical(
                    model, loader(args, "test"), manager, args.max_steps, args.top_k, path
                )
            )
            print(path)
            continue
        actual, predicted = [], []
        regrets = []
        eligible_count = beneficial_count = 0
        with torch.inference_mode():
            for batch in loader(args, "test"):
                atoms, current, clean = manager.move(batch)
                i, j, states, old, mask = candidates(atoms, current)
                exact = reconstruction_deltas(clean, i, j, states, old)
                scores = model(atoms, current)
                actual.append((exact[mask] < 0).cpu().numpy())
                predicted.append((-scores[mask]).cpu().numpy())
                regret, eligible, beneficial = first_edit_metrics(exact, scores, mask)
                regrets.append(regret.cpu().numpy())
                eligible_count += eligible.sum().item()
                beneficial_count += (eligible & beneficial).sum().item()
        actual, predicted = np.concatenate(actual), np.concatenate(predicted)
        regret = np.concatenate(regrets)
        print(
            name,
            {
                "pr_auc": average_precision_score(actual, predicted),
                "f1_at_zero": f1_score(actual, np.array(predicted) > 0, zero_division=0),
                "top1_beneficial_rate_given_improvable": (
                    beneficial_count / eligible_count if eligible_count else None
                ),
                "top1_beneficial_count": beneficial_count,
                "improvable_graph_count": eligible_count,
                "graphs_with_candidates": len(regret),
                "mean_first_edit_regret": float(regret.mean()) if len(regret) else None,
            },
        )
