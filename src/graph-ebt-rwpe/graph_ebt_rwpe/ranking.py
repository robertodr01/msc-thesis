"""Matched edits of typed proposals for energy supervision and evaluation."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def matched_edits(logits, target, mask):
    """Build better/worse proposals with the same confidence and bond count per edit."""
    batch = torch.arange(len(logits), device=logits.device)
    positive = mask & (target > 0)
    negative = mask & (target == 0)
    presence = logits[..., 1:].logsumexp(-1) - logits[..., 0]
    pos = presence.masked_fill(~positive, torch.inf).argmin(-1)
    neg = presence.masked_fill(~negative, -torch.inf).argmax(-1)
    pos_vector, neg_vector = logits[batch, pos], logits[batch, neg]
    true_type = target[batch, pos].clamp_min(1)

    def preferred_type(vectors):
        best = vectors[:, 1:].argmax(-1) + 1
        return swap_classes(vectors, best, true_type)

    pos_vector, neg_vector = preferred_type(pos_vector), preferred_type(neg_vector)
    pos_first = presence[batch, pos] >= presence[batch, neg]
    strong = torch.where(pos_first[:, None], pos_vector, neg_vector)
    weak = torch.where(pos_first[:, None], neg_vector, pos_vector)
    connectivity_better = logits.clone()
    connectivity_worse = logits.clone()
    connectivity_better[batch, pos], connectivity_better[batch, neg] = strong, weak
    connectivity_worse[batch, pos], connectivity_worse[batch, neg] = weak, strong
    connectivity_valid = (
        positive.any(-1) & negative.any(-1) & (presence[batch, pos] != presence[batch, neg])
    )

    # Swap the true type with the strongest alternative while keeping presence fixed.
    vector = logits[batch, pos]
    incorrect = (
        vector[:, 1:]
        .masked_fill(
            torch.arange(1, vector.shape[-1], device=vector.device) == true_type[:, None],
            -torch.inf,
        )
        .argmax(-1)
        + 1
    )
    swapped = swap_classes(vector, true_type, incorrect)
    true_score, other_score = vector[batch, true_type], vector[batch, incorrect]
    correct_first = true_score >= other_score
    type_better, type_worse = logits.clone(), logits.clone()
    type_better[batch, pos] = torch.where(correct_first[:, None], vector, swapped)
    type_worse[batch, pos] = torch.where(correct_first[:, None], swapped, vector)
    type_valid = positive.any(-1) & (true_score != other_score)
    return {
        "connectivity": (connectivity_better, connectivity_worse, connectivity_valid),
        "bond_type": (type_better, type_worse, type_valid),
    }


def swap_classes(vectors, a, b):
    batch = torch.arange(len(vectors), device=vectors.device)
    swapped = vectors.clone()
    swapped[batch, a], swapped[batch, b] = vectors[batch, b], vectors[batch, a]
    return swapped


def energy_gaps(model, inputs, candidate, logits, target):
    """Return E(worse) - E(better); a positive gap rewards the correct order."""
    x, context, nodes = inputs
    gaps = {}
    for kind, (better, worse, valid) in matched_edits(
        logits.detach(), target, candidate.mask
    ).items():
        low = model(x, context, candidate.adjacency(better), nodes)
        high = model(x, context, candidate.adjacency(worse), nodes)
        gaps[kind] = high - low, valid
    return gaps


def ranking_loss(gaps, margin):
    values = torch.cat([F.relu(margin - gap) * valid for gap, valid in gaps.values()])
    count = torch.cat([valid for _, valid in gaps.values()]).sum()
    return values.sum() / count.clamp_min(1)
