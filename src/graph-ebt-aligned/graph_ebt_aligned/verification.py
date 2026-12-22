"""Whole-graph self-verification on shared prefixes of independent proposals."""

from dataclasses import replace

import numpy as np
import torch
from graph_ebt_rwpe.completion import graph_metrics
from tqdm.auto import tqdm

from graph_ebt_aligned.dynamics import initialize, refine


def gaussian_verification(
    records, module, cutoff, seed, steps, stochastic, budgets=(1, 2, 4, 8, 16)
):
    spec = replace(module.spec, steps=steps, noise_eval=module.spec.noise_eval if stochastic else 0)
    rng = torch.Generator().manual_seed(seed)
    selectors = ("energy", "confidence", "random", "oracle")
    rows = []
    offset = 0
    for batch, (inputs, candidate, _, target) in enumerate(tqdm(records, desc="Gaussian pools")):
        scores, confidences, errors, ranks = [], [], [], []
        mask = candidate.mask
        for draw in range(max(budgets)):
            initial = initialize(
                candidate,
                rng,
                method=spec.initial,
                marginal=module.marginal,
                std=module.optimization["init_std"],
            )
            noise = torch.Generator().manual_seed(seed + 50000 + batch * max(budgets) + draw)
            post, _ = refine(
                module.network,
                inputs,
                initial,
                spec,
                rng=noise,
                alpha=module.alpha,
                norm=module.norm,
            )
            state = (post[-1] if post else initial).detach()
            with torch.no_grad():
                p = state.softmax(-1)
                energy = module.network(*inputs[:2], candidate.from_probabilities(p), inputs[-1])
                confidence = (state.log_softmax(-1).amax(-1) * mask).sum(-1)
            values, _ = graph_metrics(
                state.cpu().numpy(), target.cpu().numpy(), mask.cpu().numpy(), cutoff
            )
            errors.append(values["errors"])
            ranks.append(values["mrr"])
            scores.append(energy.cpu().numpy())
            confidences.append(confidence.cpu().numpy())
        e, q, d, mrr = (np.stack(series, axis=1) for series in (scores, confidences, errors, ranks))
        random = np.random.default_rng(seed + batch)
        for k in budgets:
            a, b = np.triu_indices(k, 1)
            energy_delta = e[:, a] - e[:, b]
            error_delta = d[:, a] - d[:, b]
            eligible = error_delta != 0
            agreement = (np.sign(energy_delta) == np.sign(error_delta)).astype(float)
            agreement[energy_delta == 0] = 0.5
            oracle = d[:, :k].min(1)
            choices = (
                e[:, :k].argmin(1),
                q[:, :k].argmax(1),
                random.integers(k, size=len(d)),
                d[:, :k].argmin(1),
            )
            for method, pick in zip(selectors, choices, strict=True):
                for i, index in enumerate(pick):
                    correlation = None
                    if k > 1 and np.std(e[i, :k]) > 0 and np.std(d[i, :k]) > 0:
                        correlation = float(np.corrcoef(e[i, :k], d[i, :k])[0, 1])
                    rows.append(
                        dict(
                            graph=offset + i,
                            candidates=k,
                            method=method,
                            choice=int(index),
                            errors=int(d[i, index]),
                            exact=int(d[i, index] == 0),
                            mrr=float(mrr[i, index]) if np.isfinite(mrr[i, index]) else None,
                            pool_mean_errors=float(d[i, :k].mean()),
                            pool_exact_rate=float((d[i, :k] == 0).mean()),
                            oracle_covered=int(oracle[i] == 0),
                            oracle_gap=int(d[i, index] - oracle[i]),
                            comparable_pairs=int(eligible[i].sum()),
                            preference_correct=float(agreement[i, eligible[i]].sum()),
                            energy_error_correlation=correlation,
                        )
                    )
        offset += len(target)
    summary = []
    for k in budgets:
        for method in selectors:
            group = [r for r in rows if r["candidates"] == k and r["method"] == method]
            means = {}
            for key in (
                "errors",
                "exact",
                "mrr",
                "pool_mean_errors",
                "pool_exact_rate",
                "oracle_covered",
                "oracle_gap",
                "energy_error_correlation",
            ):
                values = [r[key] for r in group if r[key] is not None]
                means[key] = float(np.mean(values)) if values else None
            pairs = sum(r["comparable_pairs"] for r in group)
            summary.append(
                dict(
                    candidates=k,
                    method=method,
                    **means,
                    preference_accuracy=sum(r["preference_correct"] for r in group) / pairs
                    if pairs
                    else None,
                )
            )
    return summary, rows
