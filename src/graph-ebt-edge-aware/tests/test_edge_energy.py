"""Graph symmetry, local scaling and higher-order refinement."""

import pytest
import torch
from graph_ebt_aligned.dynamics import Dynamics, TypedCandidate, refine
from graph_ebt_edge_aware.model import EdgeEnergy


@pytest.mark.parametrize("aggregation", ["all", "unknown"])
def test_symmetry_padding_and_permutation(aggregation):
    torch.manual_seed(4)
    model = EdgeEnergy(8, 2, 2, aggregation=aggregation).double()
    x = torch.eye(4, dtype=torch.float64)[None]
    context = torch.zeros(1, 4, 4, dtype=torch.long)
    context[0, 0, 1] = context[0, 1, 0] = 1
    nodes = torch.tensor([[True, True, True, False]])
    candidate = TypedCandidate(context, nodes)
    z = torch.randn(1, 6, 5, dtype=torch.float64)
    p = candidate.from_probabilities(z.softmax(-1))
    h, e = model.encode(x, context, p, nodes)
    assert e[0, 3].count_nonzero() == 0
    torch.testing.assert_close(e, e.transpose(1, 2))
    order = torch.tensor([2, 3, 0, 1])
    perm = x[:, order], context[:, order][:, :, order], p[:, order][:, :, order], nodes[:, order]
    hp, ep = model.encode(*perm)
    torch.testing.assert_close(hp, h[:, order])
    torch.testing.assert_close(ep, e[:, order][:, :, order])
    torch.testing.assert_close(model(*perm), model(x, context, p, nodes))
    trimmed = (x[:, :3], context[:, :3, :3], p[:, :3, :3], nodes[:, :3])
    torch.testing.assert_close(model(*trimmed), model(x, context, p, nodes))


@pytest.mark.parametrize("truncate", [False, True])
def test_local_alpha_and_mixed_derivatives(truncate):
    model = EdgeEnergy(4, 1, 1, rwpe={"mode": "candidate"}, aggregation="unknown").double()
    x = torch.eye(4, dtype=torch.float64)[None, :3]
    context = torch.zeros(1, 3, 3, dtype=torch.long)
    nodes = torch.ones(1, 3, dtype=torch.bool)
    z = torch.randn(1, 3, 5, dtype=torch.float64, requires_grad=True)
    candidate = TypedCandidate(context, nodes)

    def energy(raw):
        return model(x, context, candidate.from_probabilities(raw.softmax(-1)), nodes)

    assert torch.autograd.gradcheck(energy, (z,), fast_mode=True)
    assert torch.autograd.gradgradcheck(energy, (z,), fast_mode=True)
    spec = Dynamics(
        mode="official_ebt_gradient",
        alpha_scope="pair",
        energy_temperature=9,
        steps=2,
        truncate=truncate,
    )
    trace = []
    norm = torch.nn.RMSNorm(5).double()
    updates, _ = refine(
        model,
        (x, context, nodes),
        z,
        spec,
        rng=torch.Generator(),
        training=True,
        norm=norm,
        trace=trace,
    )
    probability = z.softmax(-1)
    total, local = model.energy_terms(x, context, candidate.from_probabilities(probability), nodes)
    (gradient,) = torch.autograd.grad(total.sum(), probability)
    alpha = (local[:, candidate.i, candidate.j, None] / 9).exp()
    torch.testing.assert_close(updates[0], norm(probability - alpha * gradient))
    assert trace[0]["effective_alpha"] == alpha.detach().flatten().tolist()
    updates[-1].square().sum().backward()
    grad = model.candidate_projection.weight.grad
    assert grad.isfinite().all() and grad.abs().max() > 0


def test_other_pair_contributes_to_global_gradient():
    torch.manual_seed(9)
    model = EdgeEnergy(
        8, 2, 2, features=("distance", "component", "common_neighbors", "atom_pair", "degree")
    ).double()
    x = torch.eye(4, dtype=torch.float64)[None]
    context = torch.zeros(1, 4, 4, dtype=torch.long)
    nodes = torch.ones(1, 4, dtype=torch.bool)
    candidate = TypedCandidate(context, nodes)
    z = torch.randn(1, 6, 5, dtype=torch.float64, requires_grad=True)
    total, energies = model.energy_terms(
        x, context, candidate.from_probabilities(z.softmax(-1)), nodes
    )
    (cross,) = torch.autograd.grad(energies[0, 0, 1], z, retain_graph=True)
    assert cross[0, -1].norm() > 0
    torch.testing.assert_close(total, energies.triu(1).sum((1, 2)))


def test_proposal_diversity_masks_observed_pairs():
    import numpy as np
    from graph_ebt_aligned.verification import pool_diversity

    raw = np.zeros((1, 2, 2, 5))
    raw[0, 1, 1, 4] = 4
    probability = np.ones_like(raw) / 5
    classes = np.zeros((1, 2, 2), dtype=int)
    valid = np.array([[True, False]])
    scores = pool_diversity(raw, probability, classes, valid, np.array([0]), np.array([1]))
    assert scores["distinct"][0] == 1
    assert scores["duplicate_fraction"][0] == 0.5
    assert scores["logit_rms"][0] == scores["js_divergence"][0] == scores["hamming"][0] == 0
