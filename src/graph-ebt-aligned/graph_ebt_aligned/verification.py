"""Whole-graph self-verification on shared prefixes of independent proposals."""

from dataclasses import replace

import numpy as np
import torch
from graph_ebt_rwpe.completion import decode_bonds, graph_metrics
from tqdm.auto import tqdm

from graph_ebt_aligned.dynamics import initialize, refine


def pool_diversity(raw, probs, classes, valid, left, right):
    count = valid.sum(1).clip(min=1)
    distinct = np.array([len(np.unique(graph, axis=0)) for graph in classes])
    zeros = np.zeros(len(valid))
    result = dict(
        distinct=distinct,
        duplicate_fraction=1 - distinct / classes.shape[1],
        logit_rms=zeros,
        js_divergence=zeros,
        hamming=zeros,
    )
    if not len(left):
        return result
    delta = (raw[:, left] - raw[:, right]) ** 2
    p, q = probs[:, left], probs[:, right]
    midpoint = (p + q) / 2

    def log(x):
        return np.log(x.clip(min=1e-30))

    js = (p * (log(p) - log(midpoint)) + q * (log(q) - log(midpoint))).sum(-1) / 2
    result.update(
        logit_rms=np.sqrt((delta.mean(-1) * valid[:, None]).sum(-1) / count[:, None]).mean(1),
        js_divergence=((js * valid[:, None]).sum(-1) / count[:, None]).mean(1),
        hamming=(((classes[:, left] != classes[:, right]) & valid[:, None]).sum(-1)).mean(1),
    )
    return result


def gaussian_verification(
    records, module, cutoff, seed, steps, stochastic, budgets=(1, 2, 4, 8, 16)
):
    spec = replace(module.spec, steps=steps, noise_eval=module.spec.noise_eval if stochastic else 0)
    rng = torch.Generator().manual_seed(seed)
    selectors = ("energy", "confidence", "random", "oracle")
    rows = []
    offset = 0
    for batch, (inputs, candidate, _, target) in enumerate(tqdm(records, desc="Gaussian pools")):
        scores, confidences, errors, ranks, states, distributions = [], [], [], [], [], []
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
            states.append(state.cpu().numpy())
            distributions.append(p.cpu().numpy())
            errors.append(values["errors"])
            ranks.append(values["mrr"])
            scores.append(energy.cpu().numpy())
            confidences.append(confidence.cpu().numpy())
        e, q, d, mrr = (np.stack(series, axis=1) for series in (scores, confidences, errors, ranks))
        raw = np.stack(states, axis=1)
        prob = np.stack(distributions, axis=1)
        valid = mask.cpu().numpy()
        classes = np.stack([decode_bonds(z, cutoff, valid) for z in states], axis=1)
        random = np.random.default_rng(seed + batch)
        for k in budgets:
            a, b = np.triu_indices(k, 1)
            diversity = pool_diversity(raw[:, :k], prob[:, :k], classes[:, :k], valid, a, b)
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
                            **{key: float(value[i]) for key, value in diversity.items()},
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
                "logit_rms",
                "js_divergence",
                "hamming",
                "distinct",
                "duplicate_fraction",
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
