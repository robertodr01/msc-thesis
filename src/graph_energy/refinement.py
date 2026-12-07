"""Differentiable descent on one logit per unordered pair."""

from time import perf_counter

import torch

from graph_energy.data import prediction_mask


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
    decoder=None,
    timings=None,
):
    """Unroll during training. During inference detach after every update."""
    candidate = Candidate(context, nodes) if decoder is None else decoder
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
        adjacency = candidate.adjacency(z)
        if timings is not None:
            sync()
            started = perf_counter()
        energy = model(x, context, adjacency, nodes)
        if timings is not None:
            sync()
            stop = perf_counter()
            timings["energy_seconds"] += stop - started
        grad = torch.autograd.grad(energy.sum(), z, create_graph=training)[0]
        if timings is not None:
            sync()
            timings["gradient_seconds"] += perf_counter() - stop
        if record:
            trajectory[step] = (
                z.detach(),
                energy.detach(),
                grad.detach().flatten(1).norm(dim=1),
                elapsed,
                grad.detach(),
            )
        if step < steps:
            z = z - step_size * grad
            if not training:
                z = z.detach().requires_grad_(True)
    return z if training else z.detach(), trajectory


class CategoricalCandidate(Candidate):
    """Fixed observed classes and one simplex per valid unordered pair."""

    def __init__(self, context, nodes, observed, classes, prior=None):
        super().__init__(context, nodes)
        self.classes = classes
        self.prior = prior
        self.fixed = torch.nn.functional.one_hot(observed, classes).to(context.dtype)
        self.fixed = self.fixed * self.context[..., None]

    def adjacency(self, z):
        return torch.where(self.unknown[..., None], z.softmax(-1)[:, self.index], self.fixed)

    def initialize(self, std, generator=None):
        noise = (
            torch.randn(
                (*self.mask.shape, self.classes), generator=generator, dtype=self.context.dtype
            ).to(self.context.device)
            * std
        )
        if self.prior is not None:
            noise = noise + noise.new_tensor(self.prior).log()
        return noise.masked_fill(~self.mask[..., None], 0)


def existence_logits(logits):
    return logits[..., 1:].logsumexp(-1) - logits[..., 0]
