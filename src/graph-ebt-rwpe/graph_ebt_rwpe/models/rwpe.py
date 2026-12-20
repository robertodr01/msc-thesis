"""Dense random-walk return probabilities for nonnegative edge weights."""

import torch


def random_walk_pe(
    adjacency: torch.Tensor,
    node_mask: torch.Tensor,
    walk_length: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return diagonals of P through P**K after removing loops and padding.

    Nonempty rows divide by max(weighted degree, eps). Empty rows stay zero,
    including at later powers. No self-transition is added to isolated nodes.
    """
    if walk_length < 1 or eps <= 0:
        raise ValueError("walk_length and eps must be positive")
    if not adjacency.is_floating_point():
        adjacency = adjacency.to(torch.get_default_dtype())
    valid = node_mask[:, :, None] & node_mask[:, None, :]
    diagonal = torch.eye(adjacency.shape[-1], dtype=torch.bool, device=adjacency.device)
    weights = adjacency.masked_fill(~valid | diagonal, 0)
    floor = max(eps, torch.finfo(weights.dtype).tiny)
    transition = weights / weights.sum(dim=-1, keepdim=True).clamp_min(floor)
    power = transition
    returns = [power.diagonal(dim1=-2, dim2=-1)]
    for _ in range(1, walk_length):
        power = power.bmm(transition)
        returns.append(power.diagonal(dim1=-2, dim2=-1))
    return torch.stack(returns, dim=-1)
