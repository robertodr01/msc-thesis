"""Post-hoc diagnostics. Targets are never arguments to refinement or the encoder."""

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from graph_ebt_rwpe.models.rwpe import random_walk_pe

NEAR_ZERO = 1e-8
TARGET_LOGIT = 4.0


@torch.enable_grad()
def decompose_gradient(model, x, context, nodes, candidate, logits):
    """Use one checkpoint and one candidate to isolate the structural derivative."""
    if model.training or model.encoder.mode not in {"candidate", "hybrid"}:
        raise ValueError("Gradient decomposition requires candidate RWPE in evaluation mode")
    z = logits.detach().requires_grad_(True)
    contributions = []
    for detach in (False, True):
        energy = model(x, context, candidate.adjacency(z), nodes, detach_candidate=detach)
        contributions.append(torch.autograd.grad(energy.sum(), z)[0].detach())
    total, direct = contributions
    return total, direct, total - direct


def gradient_stats(gradient, target, mask):
    """Report statistics within each label class on valid unordered pairs."""
    result = {}
    for label, name in ((1, "positive"), (0, "negative")):
        values = gradient[mask & (target == label)]
        magnitude = np.abs(values)
        oriented = values * (1 - 2 * label)
        stats = {
            "count": len(values),
            "favorable": np.mean(oriented > NEAR_ZERO) if len(values) else None,
            "unfavorable": np.mean(oriented < -NEAR_ZERO) if len(values) else None,
            "near_zero": np.mean(magnitude <= NEAR_ZERO) if len(values) else None,
            "mean_magnitude": np.mean(magnitude) if len(values) else None,
            "median_magnitude": np.median(magnitude) if len(values) else None,
        }
        result.update({f"{name}_{key}": value for key, value in stats.items()})
    return result


def component_stats(total, direct, structural, target, mask):
    total_norm, direct_norm, structural_norm = (
        np.linalg.norm(g[mask].astype(np.float64)) for g in (total, direct, structural)
    )
    orientation = 1 - 2 * target[mask]
    direct_sign = np.sign(direct[mask]) * (np.abs(direct[mask]) > NEAR_ZERO)
    total_sign = np.sign(total[mask]) * (np.abs(total[mask]) > NEAR_ZERO)
    struct_sign = np.sign(structural[mask]) * (np.abs(structural[mask]) > NEAR_ZERO)
    product = direct_norm * structural_norm
    result = dict(
        total_norm=total_norm,
        direct_norm=direct_norm,
        structural_norm=structural_norm,
        structural_direct_ratio=structural_norm / direct_norm if direct_norm else None,
        component_cosine=(
            np.dot(direct[mask].astype(float), structural[mask]) / product if product else None
        ),
        component_sign_agreement=np.mean(direct_sign == struct_sign) if mask.any() else None,
        direct_total_sign_agreement=np.mean(direct_sign == total_sign) if mask.any() else None,
        correction_fraction=(
            np.mean((direct_sign * orientation < 0) & (total_sign * orientation > 0))
            if mask.any()
            else None
        ),
        worsening_fraction=(
            np.mean((direct_sign * orientation > 0) & (total_sign * orientation < 0))
            if mask.any()
            else None
        ),
    )
    for name, g in (("total", total), ("direct", direct), ("structural", structural)):
        result.update(
            {f"{name}_{key}": value for key, value in gradient_stats(g, target, mask).items()}
        )
    return result


def reconstruction(logits, target, mask):
    y, z = target[mask], logits[mask]
    return {
        "average_precision": float(average_precision_score(y, z)) if y.any() else None,
        "bce": float(np.mean(np.logaddexp(0, z) - y * z)) if len(y) else None,
    }


@torch.no_grad()
def energy_landscape(model, x, context, nodes, candidate, initial, target):
    """Compare finite anchors, their interpolation, and one unknown-pair edit."""
    aligned = TARGET_LOGIT * (2 * target - 1)
    relaxed_context = torch.full_like(aligned, -TARGET_LOGIT)
    yield "relaxed_target", 1.0, aligned, model(x, context, candidate.adjacency(aligned), nodes)
    yield (
        "relaxed_context",
        0.0,
        relaxed_context,
        model(x, context, candidate.adjacency(relaxed_context), nodes),
    )
    for alpha in np.linspace(0, 1, 11):
        z = initial.lerp(aligned, float(alpha))
        yield "interpolation", float(alpha), z, model(x, context, candidate.adjacency(z), nodes)
    # Edit the first valid missing edge or true non-edge per graph, holding all else fixed.
    for label, name in ((1, "missing_edge"), (0, "non_edge")):
        eligible = candidate.mask & (target == label)
        chosen = eligible & (eligible.to(torch.long).cumsum(-1) == 1)
        for value, action in ((-TARGET_LOGIT, "absent"), (TARGET_LOGIT, "present")):
            z = torch.where(chosen, value, initial)
            energy = model(x, context, candidate.adjacency(z), nodes)
            yield f"{name}_{action}", value, z, energy.masked_fill(~eligible.any(-1), torch.nan)


@torch.no_grad()
def structural_encodings(context, adjacency, target, nodes, walk_length):
    return tuple(
        random_walk_pe(graph, nodes, walk_length).cpu().numpy()
        for graph in (context, adjacency, target)
    )


def representation_stats(context, candidate, target, nodes):
    """Node variance and RMSE over valid nodes and walk lengths for one graph."""
    observed, current, clean = (pe[nodes] for pe in (context, candidate, target))
    return {
        "context_node_variance": np.var(observed, axis=0).mean(),
        "candidate_node_variance": np.var(current, axis=0).mean(),
        "target_node_variance": np.var(clean, axis=0).mean(),
        "candidate_target_rmse": np.sqrt(np.mean((current - clean) ** 2)),
        "context_target_rmse": np.sqrt(np.mean((observed - clean) ** 2)),
        "candidate_context_rmse": np.sqrt(np.mean((current - observed) ** 2)),
    }
