"""Regression tests for typed chemistry and post-hoc energy analysis."""

import numpy as np
import torch
from graph_ebt_rwpe.completion import completion_report, exact_match_threshold, graph_metrics
from graph_ebt_rwpe.data import molecule_graph
from graph_ebt_rwpe.models.transformer import GraphEnergyTransformer
from graph_ebt_rwpe.refinement import Candidate, refine


def test_typed_graph_and_differentiable_refinement():
    x, target, nodes = molecule_graph("CC=C", max_nodes=4, typed=True)
    x, target, nodes = x[None], target[None], nodes[None]
    context = target.clone()
    context[:, 0, 1] = context[:, 1, 0] = 0
    candidate = Candidate(context, nodes)
    z = candidate.initialize(1, torch.Generator().manual_seed(7))
    adjacency = candidate.adjacency(z)
    assert torch.equal(adjacency, adjacency.transpose(1, 2))
    assert adjacency[0, 1, 2, 2] == 1
    assert not adjacency[0, 3].any()
    assert not adjacency[0, 1, 1].any()
    torch.testing.assert_close(adjacency[0, 0, 1].sum(), torch.tensor(1.0))
    model = GraphEnergyTransformer(
        hidden_dim=8,
        num_layers=1,
        num_heads=2,
        edge_dim=9,
        rwpe={"mode": "candidate", "walk_length": 4},
    )
    refined, _ = refine(model, x, context, nodes, 3, 1.0, training=True, initial=z)
    labels = target[:, candidate.i, candidate.j]
    torch.nn.functional.cross_entropy(refined[candidate.mask], labels[candidate.mask]).backward()
    gradients = [p.grad for p in model.encoder.rwpe_candidate.parameters()]
    assert all(grad is not None and grad.isfinite().all() for grad in gradients)
    assert sum(grad.abs().sum() for grad in gradients) > 0
    aromatic = molecule_graph("c1ccccc1", typed=True)[1]
    triple = molecule_graph("CC#N", typed=True)[1]
    assert aromatic.max() == 4 and triple.max() == 3


def test_exact_threshold_and_wrong_type():
    logits = np.array([[[0, 4, 0], [0, 1, 0]], [[0, 4, 0], [0, 1, 0]]], dtype=float)
    target = np.array([[1, 0], [2, 0]])
    mask = np.ones_like(target, dtype=bool)
    threshold = exact_match_threshold(logits, target, mask)
    values, _ = graph_metrics(logits, target, mask, threshold)
    np.testing.assert_array_equal(values["exact_match"], [True, False])
    np.testing.assert_array_equal(values["connectivity_exact_match"], [True, True])
    np.testing.assert_array_equal(values["wrong_bond_types"], [0, 1])
    np.testing.assert_array_equal(values["mrr"], [1, 1])


def test_energy_decrease_can_increase_reconstruction_error():
    arrays = {}
    for step, logits in enumerate((np.array([[1.0, -1.0]]), np.array([[-1.0, 1.0]]))):
        for key, value in {
            "logits": logits,
            "target": np.array([[1, 0]]),
            "mask": np.ones((1, 2), dtype=bool),
            "energy": np.array([-float(step)]),
            "gradient": np.array([[2.0, -2.0]]),
        }.items():
            arrays[f"{key}_{step}"] = value
    rows, graphs = completion_report(arrays, threshold=0.0, step_size=1.0)
    assert rows[1]["energy_decrease_fraction"] == 1
    assert rows[1]["more_errors_given_energy_decrease"] == 1
    assert rows[1]["task_descent_direction_fraction"] == 0
    assert graphs[1]["delta_errors"] == 2
    assert graphs[1]["predicted_delta_energy"] == -8
