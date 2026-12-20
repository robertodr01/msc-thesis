"""Differentiable descent on one logit per unordered pair."""

from time import perf_counter

import torch

from graph_ebt_rwpe.data import prediction_mask


class Candidate:
    def __init__(self, context, nodes):
        n = context.shape[-1]
        valid = nodes[:, :, None] & nodes[:, None, :]
        visible = (context.bool() & valid).triu(diagonal=1)
        self.context = (visible | visible.transpose(-1, -2)).to(context.dtype)
        self.i, self.j = torch.triu_indices(n, n, 1, device=context.device)
        mask = prediction_mask(self.context, nodes)
        self.mask = mask[:, self.i, self.j]
        self.unknown = mask | mask.transpose(-1, -2)
        # Map both directions to the same packed logit. Diagonal is masked out.
        self.index = torch.zeros((n, n), dtype=torch.long, device=context.device)
        ids = torch.arange(len(self.i), device=context.device)
        self.index[self.i, self.j] = self.index[self.j, self.i] = ids

    def adjacency(self, z):
        return torch.where(self.unknown, z.sigmoid()[:, self.index], self.context)

    def initialize(self, std, generator=None):
        # CPU generator makes initial draws reproducible across device types.
        z = torch.randn(self.mask.shape, generator=generator, dtype=self.context.dtype)
        return (z.to(self.context.device) * std).masked_fill(~self.mask, 0)


@torch.enable_grad()
def refine(
    model,
    x,
    context,
    nodes,
    steps,
    step_size,
    init_std=1.0,
    *,
    training=False,
    initial=None,
    capture=None,
    synchronize=None,
):
    """Unroll during training. During inference detach after every update."""
    candidate = Candidate(context, nodes)
    z = candidate.initialize(init_std) if initial is None else initial
    z = z.detach().requires_grad_(True)
    sync = synchronize or (lambda: None)
    sync()
    start = perf_counter()
    trajectory = {}
    for step in range(steps + 1):
        record = capture is not None and step in capture
        if record:
            sync()
            elapsed = perf_counter() - start
        if step == steps and not record:
            break
        energy = model(x, context, candidate.adjacency(z), nodes)
        grad = torch.autograd.grad(energy.sum(), z, create_graph=training)[0]
        if record:
            trajectory[step] = (
                z.detach(),
                energy.detach(),
                grad.detach().norm(dim=1),
                elapsed,
                grad.detach(),
            )
        if step < steps:
            z = z - step_size * grad
            if not training:
                z = z.detach().requires_grad_(True)
    return z if training else z.detach(), trajectory
