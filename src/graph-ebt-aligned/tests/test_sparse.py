"""Sparse graph diagnostics and objective checks."""

import numpy as np
import pytest
import torch
from graph_ebt_aligned.dynamics import Dynamics, TypedCandidate, initialize, refine, train_marginal
from graph_ebt_aligned.objectives import typed_loss
from graph_ebt_aligned.sparse import oracle_topk, threshold_sweep
from graph_ebt_rwpe.completion import graph_metrics, presence_logits
from torch.nn import functional as F


def test_factorization_and_balance_gradients():
    z = torch.randn(1, 4, 5, dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[0, 0, 2, 4]])
    mask = torch.tensor([[True, True, True, False]])
    scores = z[mask]
    selected = target[mask]
    expected = F.cross_entropy(scores, selected)
    assert torch.equal(typed_loss(z, target, mask), expected)
    # Empirical presence weight and the positive fraction recover the original CE.
    torch.testing.assert_close(
        typed_loss(z, target, mask, mode="factorized", weight=1 / 3, beta=1 / 3), expected
    )
    for weight in (0.25, 0.5, 0.75):
        value = typed_loss(z, target, mask, mode="balanced", weight=weight)
        want = (1 - weight) * F.cross_entropy(scores[:2], selected[:2])
        want = want + weight * F.cross_entropy(scores[2:], selected[2:])
        torch.testing.assert_close(value, want)
    for mode in ("balanced", "factorized"):

        def fn(x, mode=mode):
            return typed_loss(x, target, mask, mode=mode, weight=0.37)

        assert torch.autograd.gradcheck(fn, (z,))
        assert torch.autograd.gradgradcheck(fn, (z,))
        empty = typed_loss(z, target, torch.zeros_like(mask), mode=mode)
        assert empty == 0
        assert torch.autograd.grad(empty, z)[0].count_nonzero() == 0
    torch.testing.assert_close(
        typed_loss(z, target, mask & (target == 0), mode="balanced", weight=0.75),
        F.cross_entropy(scores[:2], selected[:2]),
    )


def test_decoding_raw_states_and_threshold_optima():
    z = np.array(
        [[[0.4, -0.5, 0, 0.2, 0.6], [1, 0, -0.1, -2, 0.1], [-0.3, 0.2, 0, -1, 2], [1, 1, 0, 0, 0]]],
        dtype=np.float32,
    )
    y = np.array([[4, 0, 4, 0]])
    mask = np.array([[True, True, True, False]])
    assert not np.allclose(presence_logits(z), presence_logits(z / 10))
    p = z - np.log(np.exp(z).sum(-1, keepdims=True))
    np.testing.assert_allclose(presence_logits(z), presence_logits(p), atol=1e-6)
    rules, _ = threshold_sweep(z, y, mask, -0.8816981315612793)
    for row in rules:
        actual, _ = graph_metrics(z, y, mask, row["cutoff"])
        assert actual["errors"].mean() == row["errors"]
        assert actual["exact_match"].mean() == row["typed_exact"]
    ranking = oracle_topk(z, y, mask)
    assert ranking[0]["k"] == 2 and ranking[0]["typed_exact"] == 1
    random = oracle_topk(z, y, mask, random_seed=42)
    assert random == oracle_topk(z, y, mask, random_seed=42)


def test_marginal_smoothing_and_label_free_initialization():
    context = torch.zeros(3, 3, dtype=torch.long)
    nodes = torch.ones(3, dtype=torch.bool)
    target = context.clone()
    target[0, 1] = target[1, 0] = 2
    prior, counts = train_marginal([dict(context=context, nodes=nodes, target=target)])
    assert counts.tolist() == [3, 1, 2, 1, 1]
    candidate = TypedCandidate(context[None], nodes[None])
    seed = torch.Generator()
    gaussian = initialize(candidate, seed.manual_seed(2), method="gaussian")
    marginal = initialize(candidate, seed.manual_seed(2), method="marginal", marginal=prior)
    torch.testing.assert_close(marginal, gaussian + prior.log())
    assert (marginal.softmax(-1)[..., 0] > gaussian.softmax(-1)[..., 0]).all()
    with pytest.raises(ValueError, match="requires diagnostic targets"):
        refine(None, None, None, Dynamics(), rng=seed, oracle_positive_weight=0.5)


def test_training_target_cannot_change_sparse_candidate(tmp_path):
    from graph_ebt_aligned.training import AlignedModel

    prior = torch.tensor([0.92, 0.05, 0.01, 0.01, 0.01])
    module = AlignedModel(
        dict(
            hidden_dim=8,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            rwpe=dict(mode="candidate", walk_length=3),
        ),
        Dynamics(initial="marginal", truncate=True),
        42,
        dict(init_std=1.0, loss="balanced"),
        prior,
    )
    module.trace_path = tmp_path / "trace.jsonl"
    initial_rng = module.train_rng.get_state()
    context = torch.zeros(1, 3, 3, dtype=torch.long)
    batch = dict(
        x=torch.ones(1, 3, 4),
        context=context,
        nodes=torch.ones(1, 3, dtype=torch.bool),
        graph_id=torch.tensor([0]),
        target=context.clone(),
    )
    first, *_ = module.objective(batch, True)
    batch["target"][0, 0, 1] = batch["target"][0, 1, 0] = 2
    module.train_rng.set_state(initial_rng)
    second, *_ = module.objective(batch, True)
    before, after = module.trace_path.read_text().splitlines()
    assert before == after
    assert not torch.isclose(first, second)
