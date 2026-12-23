"""Per-graph aligned EBT diagnostics and transition summaries."""

import numpy as np
import torch
from graph_ebt_rwpe.completion import (
    alignment,
    decode_bonds,
    graph_metrics,
    presence_logits,
    task_loss_gradient,
)
from graph_ebt_rwpe.metrics import link_metrics
from graph_ebt_rwpe.models.rwpe import random_walk_pe


def analyze(states, candidate, inputs, target, cutoff, walk_length):
    _, _, nodes = inputs
    mask = candidate.mask.cpu().numpy()
    target = target.cpu().numpy()
    rows, graphs = [], []
    previous = None
    previous_step = None
    for step, batches in sorted(states.items()):
        state = {key: torch.cat(parts) for key, parts in batches.items()}
        z, e, gz, gp, update, noise = (
            state[k]
            for k in ("logits", "energy", "grad_logit", "grad_probability", "update", "noise")
        )
        z_np = z.numpy()
        values, task_gradient = graph_metrics(z_np, target, mask, cutoff)
        p = z.softmax(-1)
        n = mask.sum(1).clip(min=1)
        active = torch.from_numpy(mask)
        correct = p.gather(-1, torch.from_numpy(target)[..., None]).squeeze(-1)
        confidence = p.amax(-1)
        entropy = -(p * z.log_softmax(-1)).sum(-1)
        # Reconstruct the nonnegative candidate adjacency on CPU for structural measurements.
        dense = candidate.from_probabilities(p)
        rwpe = random_walk_pe(dense[..., 1:].sum(-1), nodes, walk_length)
        num_nodes = nodes.sum(-1, keepdim=True).clamp_min(1)
        node_mean = rwpe.sum(1) / num_nodes
        node_var = ((rwpe - node_mean[:, None]) ** 2 * nodes[..., None]).sum(1) / num_nodes
        gz_norm = gz.flatten(1).norm(dim=1).numpy()
        gp_norm = gp.flatten(1).norm(dim=1).numpy()
        update_dot, update_cosine = alignment(-update.numpy(), task_gradient)
        gradient_point = z + noise
        _, local_task_gradient = task_loss_gradient(gradient_point.numpy(), target, mask)
        _, logit_cosine = alignment(gz.numpy(), local_task_gradient)
        # Ambient probability derivative aligned with CE evaluated at the same
        # normalized state treated as post-update logits, as in the official recurrence.
        _, ambient_task_gradient = task_loss_gradient(
            gradient_point.softmax(-1).numpy(), target, mask
        )
        _, probability_cosine = alignment(gp.numpy(), ambient_task_gradient)
        edge_ratio = (gz.norm(dim=-1) / gp.norm(dim=-1).clamp_min(1e-12)).numpy()
        high = active.numpy() & (confidence.numpy() >= 0.9)
        low = active.numpy() & ~high
        values.update(
            energy=e.numpy(),
            node_count=nodes.sum(-1).numpy(),
            unknown_pairs=mask.sum(-1),
            grad_logit_norm=gz_norm,
            grad_probability_norm=gp_norm,
            update_norm=update.flatten(1).norm(dim=1).numpy(),
            noise_norm=noise.flatten(1).norm(dim=1).numpy(),
            energy_logit_ce_cosine=logit_cosine,
            ambient_energy_ce_cosine=probability_cosine,
            applied_update_ce_cosine=update_cosine,
            favorable_update=update_dot > 0,
            has_update=(update.flatten(1).norm(dim=1) > 0).numpy(),
            soft_density=((p[..., 1:].sum(-1) * active).sum(1).numpy() / n),
            soft_expected_unknown_bonds=(p[..., 1:].sum(-1) * active).sum(1).numpy(),
            soft_expected_total_bonds=dense[..., 1:].sum((-1, -2, -3)).numpy() / 2,
            entropy=(entropy * active).sum(1).numpy() / n,
            confidence=(confidence * active).sum(1).numpy() / n,
            target_probability=(correct * active).sum(1).numpy() / n,
            rwpe_node_variance=node_var.mean(-1).numpy(),
            high_confidence_jacobian_ratio=_masked_ratio(edge_ratio, high),
            lower_confidence_jacobian_ratio=_masked_ratio(edge_ratio, low),
        )
        for cls in range(p.shape[-1]):
            values[f"prob_class_{cls}"] = (p[..., cls] * active).sum(1).numpy() / n
        predictions = decode_bonds(z_np, cutoff, mask)
        missing_target = (target > 0) & mask
        values["no_bond_baseline_errors"] = missing_target.sum(-1)
        values["predicted_unknown_bonds"] = ((predictions > 0) & mask).sum(-1)
        values["missing_bond_recall"] = _masked_ratio(predictions > 0, missing_target)
        if previous is None:
            initial_log_p = z.log_softmax(-1)
            initial_confidence = confidence.numpy()
            initial_prediction = predictions
        valid_pairs = mask.sum(1).clip(min=1)
        kl = (initial_log_p.exp() * (initial_log_p - z.log_softmax(-1))).sum(-1).clamp_min(0)
        values["mean_kl"] = (kl.numpy() * mask).sum(1) / valid_pairs
        values["changed_pairs"] = ((predictions != initial_prediction) & mask).sum(1)
        values["corrected_pairs"] = (
            (initial_prediction != target) & (predictions == target) & mask
        ).sum(1)
        values["spoiled_pairs"] = (
            (initial_prediction == target) & (predictions != target) & mask
        ).sum(1)
        for label, subset in (
            ("high_confidence", initial_confidence >= 0.9),
            ("lower_confidence", initial_confidence < 0.9),
        ):
            for status, correct_at_start in (
                ("initially_right", initial_prediction == target),
                ("initially_wrong", initial_prediction != target),
            ):
                eligible = subset & correct_at_start & mask
                for name, measure in (
                    ("gradient", gz.norm(dim=-1).numpy()),
                    ("update", update.norm(dim=-1).numpy()),
                    ("accuracy", predictions == target),
                ):
                    values[f"{label}_{status}_{name}"] = _masked_ratio(measure, eligible)
        if previous is None:
            initially_wrong = (predictions != target) & mask
            values["initial_confidence"] = values["confidence"]
        else:
            values.update(
                initial_confidence=previous["initial_confidence"],
                delta_energy=values["energy"] - previous["energy"],
                delta_task_loss=values["task_loss"] - previous["task_loss"],
                delta_errors=values["errors"] - previous["errors"],
                delta_target_probability=values["target_probability"]
                - previous["target_probability"],
                initial_error_correction=_masked_ratio(predictions == target, initially_wrong),
            )
        row = dict(step=step, previous_captured_step=previous_step)
        for key, v in values.items():
            valid = np.isfinite(v)
            row[key] = float(v[valid].mean()) if valid.any() else None
        stats = link_metrics(presence_logits(z_np), target > 0, mask, threshold=cutoff)
        row.update(average_precision=stats["average_precision"], roc_auc=stats["roc_auc"])
        pair_count = mask.sum(1)
        row["masked_cross_entropy"] = (
            float(np.average(values["task_loss"], weights=pair_count)) if pair_count.any() else None
        )
        if previous is not None:
            down = values["delta_energy"] < 0
            error_change = values["delta_errors"]
            for key, select in (
                ("improved", error_change < 0),
                ("unchanged", error_change == 0),
                ("worsened", error_change > 0),
            ):
                row[f"{key}_fraction"] = float(select.mean())
                row[f"{key}_given_energy_decrease"] = (
                    float(select[down].mean()) if down.any() else None
                )
            row["energy_decrease_fraction"] = float(down.mean())
        rows.append(row)
        graphs.extend(
            dict(
                step=step,
                previous_captured_step=previous_step,
                graph=i,
                **{k: v[i].item() if np.isfinite(v[i]) else None for k, v in values.items()},
            )
            for i in range(len(target))
        )
        previous = values
        previous_step = step
    return rows, graphs


def _masked_ratio(value, mask):
    count = mask.sum(1)
    return np.divide((value * mask).sum(1), count, out=np.full(len(mask), np.nan), where=count > 0)
