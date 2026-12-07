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


@torch.no_grad()
def categorical_anchors(model, x, context, nodes, candidate, target, trajectory):
    valid = candidate.mask
    positive = target.gt(0) & valid
    indexes = torch.arange(target.shape[-1], device=target.device)

    def order(mask):
        return (indexes + target.shape[-1] * (~mask).long()).argsort(-1)

    counts = positive.sum(-1, keepdim=True)
    # Move the existing bond categories to negatives first, preserving their histogram.
    source = target.gather(1, order(positive))
    priority = indexes + target.shape[-1] * (positive.long() + 2 * (~valid).long())
    rank = priority.argsort(-1).argsort(-1)
    incorrect = source.gather(1, rank).masked_fill((rank >= counts) | ~valid, 0)
    clean = target.masked_fill(~valid, 0)
    wrong = torch.where(clean > 0, clean.remainder(candidate.classes - 1) + 1, 0)
    wrong_both = torch.where(incorrect > 0, incorrect.remainder(candidate.classes - 1) + 1, 0)
    anchors = {
        "target": clean,
        "context": torch.zeros_like(target),
        "incorrect": incorrect,
        "wrong_types": wrong,
        "wrong_topology_and_types": wrong_both,
        "excessive": clean + ((~positive & valid) & (rank < counts)).long(),
        "initial_binary": trajectory[0][0].argmax(-1),
        "refined_binary": trajectory[max(trajectory)][0].argmax(-1),
    }
    rows = []

    def record(scale, name, energy, labels):
        binary = ((labels.gt(0) != positive) & valid).sum(-1)
        categorical = ((labels != clean) & valid).sum(-1)
        rows.extend(
            {
                "graph": i,
                "scale": scale,
                "candidate": name,
                "energy": e,
                "error": b,
                "categorical_error": c,
            }
            for i, (e, b, c) in enumerate(
                zip(
                    energy.cpu().tolist(),
                    binary.cpu().tolist(),
                    categorical.cpu().tolist(),
                    strict=True,
                )
            )
        )

    for margin in (1, 2, 4, 8):
        for name, labels in anchors.items():
            logits = torch.nn.functional.one_hot(labels, candidate.classes).to(x.dtype) * margin
            energy = model(x, context, candidate.adjacency(logits), nodes)
            record(margin, name, energy, labels)
    for step, name in ((0, "initial"), (max(trajectory), "refined")):
        z, e, *_ = trajectory[step]
        record(0, name, e, z.argmax(-1))
    return rows
