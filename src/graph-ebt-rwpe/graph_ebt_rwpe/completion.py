"""Per-molecule completion metrics and diagnostics for energy descent."""

import numpy as np
from scipy.special import expit, logsumexp, softmax
from scipy.stats import spearmanr


def presence_logits(logits):
    if logits.ndim == 3:
        return logsumexp(logits[..., 1:], axis=-1) - logits[..., 0]
    return logits


def predicted_types(logits):
    if logits.ndim == 3:
        return logits[..., 1:].argmax(-1) + 1
    return np.ones(logits.shape, dtype=np.int64)


def decode_bonds(logits, threshold, mask):
    """Decode valid unknown pairs; None suppresses all predictions."""
    if threshold is None:
        return np.zeros(mask.shape, dtype=np.int64)
    return np.where(mask & (presence_logits(logits) >= threshold), predicted_types(logits), 0)


def exact_match_threshold(logits, target, mask):
    """Maximize typed exact match on validation, breaking ties toward the highest cutoff."""
    scores = presence_logits(logits)
    positive = (target > 0) & mask
    types_correct = ((predicted_types(logits) == target) | ~positive).all(axis=1)
    lower = np.where(mask & ~positive, scores, -np.inf).max(axis=1)
    upper = np.where(positive, scores, np.inf).min(axis=1)
    # A molecule is exact precisely when lower < threshold <= upper and types agree.
    feasible = types_correct & (lower < upper)
    thresholds = np.sort(np.unique(np.r_[scores[mask], 0.0]))[::-1]
    if thresholds.size:
        thresholds = np.r_[np.nextafter(thresholds[0], np.inf), thresholds]
    lower, upper = np.sort(lower[feasible]), np.sort(upper[feasible])
    counts = np.searchsorted(lower, thresholds) - np.searchsorted(upper, thresholds)
    return float(thresholds[np.argmax(counts)]) if counts.max() else 0.0


def graph_metrics(logits, target, mask, threshold):
    """Return one value per graph, counting every valid unknown pair once."""
    scores = presence_logits(logits)
    positive = (target > 0) & mask
    classes = decode_bonds(logits, threshold, mask)
    predicted = classes > 0
    order = np.argsort(-np.where(mask, scores, -np.inf), axis=1, kind="stable")
    ranked = np.take_along_axis(positive, order, axis=1)
    reciprocal = (ranked / np.arange(1, scores.shape[1] + 1)).max(axis=1)
    missing = (positive & ~predicted).sum(axis=1)
    extra = (predicted & ~positive).sum(axis=1)
    wrong = (positive & predicted & (classes != target)).sum(axis=1)
    loss, task_gradient = task_loss_gradient(logits, target, mask)
    return {
        "mrr": np.where(positive.any(axis=1), reciprocal, np.nan),
        "hits_at_1": np.where(positive.any(axis=1), ranked[:, 0], np.nan),
        "missing_bonds": missing,
        "extra_bonds": extra,
        "wrong_bond_types": wrong,
        "errors": missing + extra + wrong,
        "connectivity_exact_match": missing + extra == 0,
        "exact_match": missing + extra + wrong == 0,
        "task_loss": loss,
    }, task_gradient


def task_loss_gradient(logits, target, mask):
    """Analytic BCE or CE gradient of each graph's mean masked task loss."""
    count = mask.sum(axis=1).clip(min=1)
    if logits.ndim == 2:
        loss = np.logaddexp(0, logits) - target * logits
        gradient = (expit(logits) - target) * mask / count[:, None]
    else:
        classes = target.astype(np.int64)
        loss = logsumexp(logits, axis=-1) - np.take_along_axis(
            logits, classes[..., None], axis=-1
        ).squeeze(-1)
        labels = classes[..., None] == np.arange(logits.shape[-1])
        gradient = (softmax(logits, axis=-1) - labels) * mask[..., None] / count[:, None, None]
    return (loss * mask).sum(axis=1) / count, gradient


def alignment(energy_gradient, task_gradient):
    across_pairs = tuple(range(1, task_gradient.ndim))
    dot = (energy_gradient * task_gradient).sum(axis=across_pairs)
    norm = np.sqrt(
        (energy_gradient**2).sum(axis=across_pairs) * (task_gradient**2).sum(axis=across_pairs)
    )
    cosine = np.divide(dot, norm, out=np.full_like(dot, np.nan), where=norm > 0)
    return dot, cosine


def finite_mean(values):
    values = np.asarray(values)
    valid = np.isfinite(values)
    return float(values[valid].mean()) if valid.any() else None


def correlation(a, b):
    if np.unique(a).size > 1 and np.unique(b).size > 1:
        return float(spearmanr(a, b).statistic)
    return None


def completion_report(arrays, threshold, step_size, max_step=None):
    """Summarize states and consecutive transitions from a saved diagnostic archive."""
    rows, graph_rows = [], []
    previous = None
    steps = sorted(int(key[7:]) for key in arrays if key.startswith("logits_"))
    for step in steps:
        if max_step is not None and step > max_step:
            break
        logits, target, mask = (arrays[f"{key}_{step}"] for key in ("logits", "target", "mask"))
        per_graph, task_gradient = graph_metrics(logits, target, mask, threshold)
        summary = {
            "graph_count": len(logits),
            "ranking_graph_count": int((target * mask).any(1).sum()),
        }
        if f"energy_{step}" in arrays:
            energy = arrays[f"energy_{step}"]
            per_graph["energy"] = energy
            for key in ("gradient", "total", "direct", "structural"):
                if f"{key}_{step}" in arrays:
                    dot, cosine = alignment(arrays[f"{key}_{step}"], task_gradient)
                    per_graph[f"{key}_task_dot"] = dot
                    per_graph[f"{key}_task_cosine"] = cosine
            update_gradient = arrays[f"gradient_{step}"]
            numerical_gradient = arrays.get(f"total_{step}", update_gradient)
            energy_dot, gradient_cosine = alignment(numerical_gradient, update_gradient)
            per_graph.update(
                predicted_energy_change=-step_size * energy_dot,
                update_energy_gradient_cosine=gradient_cosine,
            )
            if previous is not None and previous[0] == step - 1:
                last = previous[1]
                delta_e = energy - last["energy"]
                delta_errors = per_graph["errors"] - last["errors"]
                delta_loss = per_graph["task_loss"] - last["task_loss"]
                down = delta_e < 0
                per_graph.update(
                    delta_energy=delta_e,
                    delta_errors=delta_errors,
                    delta_task_loss=delta_loss,
                    delta_reciprocal_rank=per_graph["mrr"] - last["mrr"],
                    predicted_delta_energy=last["predicted_energy_change"],
                    predicted_delta_task_loss=-step_size * last["gradient_task_dot"],
                )
                summary.update(
                    energy_decrease_count=int(down.sum()),
                    energy_decrease_fraction=finite_mean(down),
                    fewer_errors_given_energy_decrease=finite_mean(delta_errors[down] < 0),
                    same_errors_given_energy_decrease=finite_mean(delta_errors[down] == 0),
                    more_errors_given_energy_decrease=finite_mean(delta_errors[down] > 0),
                    task_loss_increase_given_energy_decrease=finite_mean(delta_loss[down] > 0),
                    task_descent_direction_fraction=finite_mean(last["gradient_task_dot"] > 0),
                    predicted_energy_descent_fraction=finite_mean(
                        last["predicted_energy_change"] < 0
                    ),
                    first_order_energy_change_spearman=correlation(
                        last["predicted_energy_change"], delta_e
                    ),
                    energy_error_change_spearman=correlation(delta_e, delta_errors),
                    energy_loss_change_spearman=correlation(delta_e, delta_loss),
                )
        summary.update({key: finite_mean(values) for key, values in per_graph.items()})
        rows.append(dict(step=step, threshold=threshold, **summary))
        graph_rows.extend(
            dict(
                step=step,
                graph=index,
                **{
                    key: value.item() if np.isfinite(value) else None
                    for key, value in zip(per_graph, values, strict=True)
                },
            )
            for index, values in enumerate(zip(*per_graph.values(), strict=True))
        )
        previous = step, per_graph
    return rows, graph_rows


def oracle_report(arrays, threshold, max_step=None):
    """Compare the deployed threshold and oracle count by number of hidden bonds."""
    rows = []
    steps = sorted(int(key[7:]) for key in arrays if key.startswith("logits_"))
    for step in steps:
        if max_step is not None and step > max_step:
            break
        logits, target, mask = (arrays[f"{key}_{step}"] for key in ("logits", "target", "mask"))
        scores = presence_logits(logits)
        true_type = predicted_types(logits)
        positive = mask & (target > 0)
        count = positive.sum(1)
        order = np.argsort(-np.where(mask, scores, -np.inf), axis=1, kind="stable")
        ranks = np.argsort(order, axis=1)
        for decoder, chosen in (
            ("validation_threshold", mask & (scores >= threshold)),
            ("oracle_count", mask & (ranks < count[:, None])),
        ):
            recalled = (chosen & positive).sum(1)
            recall = np.divide(recalled, count, out=np.full(len(count), np.nan), where=count > 0)
            missing = (positive & ~chosen).sum(1)
            extra = (chosen & ~positive).sum(1)
            wrong = (positive & chosen & (true_type != target)).sum(1)
            connectivity = missing + extra == 0
            exact = missing + extra + wrong == 0
            for group in ("all", *np.unique(count).tolist()):
                take = np.ones(len(count), dtype=bool) if group == "all" else count == group
                rows.append(
                    dict(
                        step=step,
                        decoder=decoder,
                        missing_count=group,
                        graph_count=int(take.sum()),
                        bond_recall=finite_mean(recall[take]),
                        missing_bonds=finite_mean(missing[take]),
                        extra_bonds=finite_mean(extra[take]),
                        wrong_bond_types=finite_mean(wrong[take]),
                        connectivity_exact_match=finite_mean(connectivity[take]),
                        exact_match=finite_mean(exact[take]),
                    )
                )
    return rows
