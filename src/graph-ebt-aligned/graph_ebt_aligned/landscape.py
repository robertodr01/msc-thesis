"""Oracle alignment and local displacement along frozen energy trajectories."""

import numpy as np
from graph_ebt_rwpe.completion import decode_bonds, presence_logits
from scipy.special import softmax


def landscape_rows(
    snapshots,
    target,
    mask,
    mode,
    indices,
    positive_weight,
    *,
    scales=None,
    gain=None,
    noise=None,
    cutoff=None,
):
    """Compare gradients of CE in the same variable used by the inner energy update."""
    positive = (target > 0) & mask
    negative = (target == 0) & mask
    labels = np.eye(5, dtype=np.float32)[target]
    n_pos = positive.sum(1, keepdims=True)
    n_neg = negative.sum(1, keepdims=True)
    balanced = positive * np.where(n_neg > 0, positive_weight, 1) / n_pos.clip(
        min=1
    ) + negative * np.where(n_pos > 0, 1 - positive_weight, 1) / n_neg.clip(min=1)
    rows = []
    for step, (z, gz, gp, update) in snapshots.items():
        p = softmax(z, axis=-1)
        ambient = mode == "official_ebt_gradient"
        # Ambient probability variables are treated as raw scores in the local CE proxy.
        latent = z if noise is None else z + noise[step]
        origin = softmax(latent, axis=-1) if ambient else latent
        energy_gradient = (gp if ambient else gz) * mask[..., None]
        ce_gradient = (softmax(origin, axis=-1) - labels) * mask[..., None]

        def graph_cosine(left, right):
            dot = (left * right).sum((1, 2))
            scale = np.linalg.norm(left, axis=(1, 2)) * np.linalg.norm(right, axis=(1, 2))
            return np.divide(dot, scale, out=np.full_like(dot, np.nan), where=scale > 0)

        standard = graph_cosine(energy_gradient, ce_gradient)
        weighted = graph_cosine(energy_gradient, ce_gradient * balanced[..., None])
        applied = graph_cosine(-update, (p - labels) * mask[..., None])
        score = presence_logits(z)
        following = presence_logits(snapshots[step + 1][0]) if step + 1 in snapshots else None
        row = dict(
            step=step,
            coordinate=mode,
            ce_cosine=float(np.nanmean(standard[indices])),
            balanced_ce_cosine=float(np.nanmean(weighted[indices])),
            update_ce_cosine=float(np.nanmean(applied[indices])) if following is not None else None,
            gradient_norm=float(np.linalg.norm(energy_gradient[indices], axis=(1, 2)).mean()),
            update_norm=float(np.linalg.norm(update[indices], axis=(1, 2)).mean())
            if following is not None
            else None,
        )
        for name, group in (("positive", positive), ("negative", negative)):
            take = group[indices]
            chosen = score[indices][take]
            ce = -np.log(np.maximum((p * labels).sum(-1)[indices][take], 1e-30))
            row[f"{name}_ce"] = float(ce.mean())
            row[f"{name}_score_mean"] = float(chosen.mean())
            row[f"{name}_score_sd"] = float(chosen.std())
            row[f"{name}_score_delta"] = (
                float((following - score)[indices][take].mean()) if following is not None else None
            )
        row["score_gap"] = row["positive_score_mean"] - row["negative_score_mean"]
        if scales is not None and following is not None:
            scale = scales[step].reshape(len(z), -1, 1)
            descent = scale * energy_gradient
            valid_scale = np.broadcast_to(scale[..., 0], mask.shape)[indices][mask[indices]]
            row["effective_alpha_mean"] = float(valid_scale.mean())
            raw_next = origin - descent
            rebase = (origin - z) * mask[..., None]
            normalized = raw_next
            if gain is not None:
                normalized = (
                    raw_next
                    * gain
                    / np.sqrt(
                        np.mean(raw_next**2, axis=-1, keepdims=True) + np.finfo(raw_next.dtype).eps
                    )
                )
            normalization = (normalized - raw_next) * mask[..., None]
            row.update(
                descent_norm=float(np.linalg.norm(descent[indices], axis=(1, 2)).mean()),
                rebase_norm=float(np.linalg.norm(rebase[indices], axis=(1, 2)).mean()),
                normalization_norm=float(
                    np.linalg.norm(normalization[indices], axis=(1, 2)).mean()
                ),
                replayed_update_linf=float(
                    np.abs((rebase - descent + normalization - update)[indices]).max()
                ),
            )
        if following is not None and cutoff is not None:
            current_decoded = decode_bonds(z, cutoff, mask)
            next_decoded = decode_bonds(snapshots[step + 1][0], cutoff, mask)
            correct = (current_decoded == target) & mask
            next_correct = (next_decoded == target) & mask
            row["corrected_per_graph"] = float((~correct & next_correct)[indices].sum(1).mean())
            row["spoiled_per_graph"] = float((correct & ~next_correct)[indices].sum(1).mean())
        if following is not None:
            next_p = softmax(snapshots[step + 1][0], axis=-1)
            row["probability_update_norm"] = float(
                np.linalg.norm((next_p - p)[indices], axis=(1, 2)).mean()
            )
        rows.append(row)
    return rows
