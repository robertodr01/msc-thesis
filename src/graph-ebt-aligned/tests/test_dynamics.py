"""Numerical derivatives, recurrence parity and graph safety."""

import pytest
import torch
from graph_ebt_aligned.dynamics import Dynamics, Replay, TypedCandidate, refine
from graph_ebt_rwpe.models.rwpe import random_walk_pe
from graph_ebt_rwpe.refinement import refine as reference_refine


def example():
    x = torch.zeros(1, 4, 4, dtype=torch.float64)
    context = torch.zeros(1, 4, 4, dtype=torch.long)
    context[0, 0, 1] = context[0, 1, 0] = 2
    nodes = torch.tensor([[True, True, True, False]])
    return x, context, nodes


def energy(x, context, adjacency, nodes):
    p = adjacency[..., 1:].sum(-1)
    return p.square().sum((1, 2)) + random_walk_pe(p, nodes, 3).square().sum((1, 2))


def test_finite_difference_logit_probability_and_hessian():
    inputs = example()
    candidate = TypedCandidate(*inputs[1:])
    z = torch.randn(1, 6, 5, dtype=torch.float64, requires_grad=True)
    p = z.softmax(-1).detach().requires_grad_()

    def ambient(probs):
        return energy(inputs[0], inputs[1], candidate.from_probabilities(probs), inputs[2])

    def logits(raw):
        return ambient(raw.softmax(-1))

    for fn, v in ((ambient, p), (logits, z)):
        assert torch.autograd.gradcheck(fn, (v,))
        assert torch.autograd.gradgradcheck(fn, (v,))


def test_logit_mode_matches_existing_refine():
    inputs = example()
    z = torch.randn(1, 6, 5, dtype=torch.float64)
    expected, _ = reference_refine(energy, *inputs, 3, 1.0, initial=z)
    post, _ = refine(energy, inputs, z, Dynamics(), rng=torch.Generator())
    torch.testing.assert_close(post[-1], expected, atol=0, rtol=0)


def test_official_update_is_raw_probability_step_then_resoftmax():
    inputs = example()
    candidate = TypedCandidate(*inputs[1:])
    first = torch.randn(1, 6, 5, dtype=torch.float64)
    z = first.clone()
    snapshots = []
    for _ in range(2):
        p = z.softmax(-1).detach().requires_grad_()
        e = energy(inputs[0], inputs[1], candidate.from_probabilities(p), inputs[2])
        (g,) = torch.autograd.grad(e.sum(), p)
        z = torch.where(candidate.mask[..., None], p - 5 * g, z)
        snapshots.append(z)
    spec = Dynamics(mode="official_ebt_gradient", alpha=5, steps=2)
    post, _ = refine(energy, inputs, first, spec, rng=torch.Generator())
    torch.testing.assert_close(post[0], snapshots[0])
    torch.testing.assert_close(post[1], snapshots[1])
    assert (post[0][candidate.mask] < 0).any()
    adjacency = candidate.from_probabilities(post[0].softmax(-1))
    assert (adjacency >= 0).all()
    torch.testing.assert_close(adjacency.sum(-1), candidate.valid.double())
    torch.testing.assert_close(adjacency, adjacency.transpose(1, 2))
    assert adjacency[0, 0, 1, 2] == 1


@pytest.mark.parametrize("mode", ["logit_gradient", "official_ebt_gradient"])
@pytest.mark.parametrize("truncate", [False, True])
def test_unrolled_outer_loss_updates_energy_parameter(mode, truncate):
    inputs = example()
    theta = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

    def model(*args):
        return theta * energy(*args)

    z = torch.randn(1, 6, 5, dtype=torch.float64)
    spec = Dynamics(mode=mode, truncate=truncate)
    post, _ = refine(model, inputs, z, spec, rng=torch.Generator(), training=True)
    target = torch.zeros(1, 6, dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(post[-1].transpose(1, 2), target)
    loss.backward()
    assert theta.grad is not None and theta.grad.isfinite() and theta.grad.abs() > 0


def test_replay_key_includes_observations_and_identity():
    inputs = example()
    candidate = TypedCandidate(*inputs[1:])
    key = Replay.keys([7], inputs, candidate.mask)
    replay = Replay(1)
    z = torch.ones(1, 6, 5, requires_grad=True)
    replay.add(key, z)
    fresh = torch.zeros_like(z)
    got, hits = replay.mix(key, fresh, 1, torch.Generator())
    assert hits == 1 and not got.requires_grad
    torch.testing.assert_close(got, z)
    corrupt = (inputs[0], torch.zeros_like(inputs[1]), inputs[2])
    fresh_keys = Replay.keys([7], corrupt, candidate.mask)
    assert replay.mix(fresh_keys, fresh, 1, torch.Generator())[1] == 0
    assert replay.mix(Replay.keys([8], inputs, candidate.mask), fresh, 1, torch.Generator())[1] == 0


def test_random_steps_and_training_noise_are_reproducible():
    inputs = example()
    initial = torch.ones(1, 6, 5, dtype=torch.float64)
    spec = Dynamics(random_steps=(2, 3), alpha_factor=2, noise_train=1)
    gen = torch.Generator()
    a, _ = refine(energy, inputs, initial, spec, rng=gen.manual_seed(7), training=True)
    b, _ = refine(energy, inputs, initial, spec, rng=gen.manual_seed(7), training=True)
    assert len(a) in (2, 3)
    torch.testing.assert_close(a[-1], b[-1])
