"""Target-derived diagnostic states, used only after inference."""

import torch


@torch.no_grad()
def energy_anchors(model, x, context, nodes, candidate, target, trajectory):
    """Match density with deterministic pair ordering and report realized errors."""
    valid = candidate.mask
    positive = target.bool() & valid
    count = positive.sum(-1, keepdim=True)
    layout = torch.arange(target.shape[-1], device=target.device)

    def take(eligible, count):
        priority = layout + target.shape[-1] * (~eligible).long()
        return (priority.argsort(-1).argsort(-1) < count) & eligible

    negative = valid & ~positive
    wrong = take(negative, count)
    wrong = wrong | take(positive, count - wrong.sum(-1, keepdim=True))
    partial = take(positive, (count + 1) // 2)
    partial = partial | take(negative, count - partial.sum(-1, keepdim=True))
    partial = partial | take(positive & ~partial, count - partial.sum(-1, keepdim=True))
    excessive = positive | take(negative, count)
    anchors = {
        "context": torch.zeros_like(positive),
        "target": positive,
        "incorrect": wrong,
        "partial": partial,
        "excessive": excessive,
        "initial_binary": (trajectory[0][0] >= 0) & valid,
        "refined_binary": (trajectory[max(trajectory)][0] >= 0) & valid,
    }
    packed = []
    for scale in (1, 2, 4, 8):
        for name, adjacency in anchors.items():
            logits = (2 * adjacency.to(target.dtype) - 1) * scale
            energy = model(x, context, candidate.adjacency(logits), nodes)
            error = (positive != adjacency).sum(-1)
            packed.append((scale, name, energy.cpu().tolist(), error.cpu().tolist()))
    for step, name in ((0, "initial"), (max(trajectory), "refined")):
        z, energy, *_ = trajectory[step]
        error = (((z >= 0) & valid) != positive).sum(-1)
        packed.append((0, name, energy.cpu().tolist(), error.cpu().tolist()))
    return [
        {"graph": i, "scale": scale, "candidate": name, "energy": e, "error": d}
        for scale, name, energies, errors in packed
        for i, (e, d) in enumerate(zip(energies, errors, strict=True))
    ]
