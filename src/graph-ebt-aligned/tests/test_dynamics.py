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


@pytest.mark.parametrize("profile", ["A5", "A6"])
def test_s2_traces_real_updates_and_terminal_truncation(profile):
    from graph_ebt_aligned.dynamics import S2_PROFILES

    inputs = example()
    candidate = TypedCandidate(*inputs[1:])
    initial = torch.ones(1, 6, 5, dtype=torch.float64)
    theta = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

    def model(*args):
        return theta * energy(*args)

    seen = set()
    for seed in range(12):
        trace = []
        post, _ = refine(
            model,
            inputs,
            initial,
            S2_PROFILES[profile],
            rng=torch.Generator().manual_seed(seed),
            training=True,
            trace=trace,
        )
        seen.add(len(trace))
        assert len(post) == len(trace)
        assert [row["higher_order"] for row in trace] == [False] * (len(trace) - 1) + [True]
        for row in trace:
            assert row["base_alpha"] == trace[0]["base_alpha"]
            assert len(row["base_alpha"]) == int(candidate.mask.sum())
            assert all(0.5 <= alpha <= 2 for alpha in row["base_alpha"])
            assert row["noise_norm"][0] > 0
            assert row["energy_update_norm"][0] > 0
        assert torch.equal(post[-1][~candidate.mask], initial[~candidate.mask])
        p = candidate.from_probabilities(post[-1].softmax(-1))
        assert torch.equal(p, p.transpose(1, 2))
        assert p[0, 0, 1, 2] == 1
        assert p[0, 3].count_nonzero() == 0
    assert seen == {2, 3, 4}
    (gradient,) = torch.autograd.grad(post[-1][candidate.mask].square().sum(), theta)
    assert gradient.isfinite() and gradient.abs() > 0


def test_replay_round_trip_retains_ages_and_matching():
    inputs = example()
    mask = TypedCandidate(*inputs[1:]).mask
    key = Replay.keys([7], inputs, mask)
    z = torch.ones(1, 6, 5)
    replay = Replay(2)
    replay.add(key, z)
    replay.add(Replay.keys([8], inputs, mask), 2 * z)
    restored = Replay(2)
    restored.load_state_dict(replay.state_dict())
    output, hits = restored.mix(key, torch.zeros_like(z), 1.0, torch.Generator())
    assert hits == 1 and restored.last_ages == [1] and restored.attempts == 1
    torch.testing.assert_close(output, z)
