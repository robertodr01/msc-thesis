"""Masked typed objectives for sparse graphs."""

import torch
from torch.nn import functional as F


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def group_weights(positive, negative, weight, *, dim=None):
    """Renormalize when a group is absent; completely empty masks get zero."""
    positive_count = positive.sum(dim=dim, keepdim=True)
    negative_count = negative.sum(dim=dim, keepdim=True)
    has_positive = positive_count > 0
    has_negative = negative_count > 0
    pos_weight = torch.where(has_negative, weight, torch.ones_like(weight))
    neg_weight = torch.where(has_positive, 1.0 - weight, torch.ones_like(weight))
    return positive * pos_weight / positive_count.clamp_min(
        1
    ) + negative * neg_weight / negative_count.clamp_min(1)


def typed_loss(logits, target, mask, *, mode="ce", weight=0.5, beta=1.0):
    if mode == "ce":
        per_pair = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        return masked_mean(per_pair, mask)
    positive = mask & (target > 0)
    negative = mask & ~positive
    weights = group_weights(positive, negative, logits.new_tensor(weight))
    if mode == "balanced":
        per_pair = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        return (weights * per_pair).sum()
    if mode != "factorized":
        raise ValueError(f"Unknown typed objective {mode}")
    types = logits[..., 1:]
    presence = types.logsumexp(-1) - logits[..., 0]
    presence_loss = F.binary_cross_entropy_with_logits(
        presence, positive.to(logits), reduction="none"
    )
    type_loss = F.cross_entropy(types.transpose(1, 2), (target - 1).clamp_min(0), reduction="none")
    return (weights * presence_loss).sum() + beta * masked_mean(type_loss, positive)
