import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from graph_energy.lightning_module import LinkPrediction
from graph_energy.models.reference_transformer import JointGraphAttention, reference_statistics
from graph_energy.models.selection import build_model, model_options
from graph_energy.refinement import Candidate, refine
from graph_energy.utils.device import DeviceManager


def fixtures():
    data = json.loads((Path(__file__).parent / "fixtures/reference_attention.json").read_text())
    model = JointGraphAttention(4, 3, 2, 2)
    model.load_state_dict({k: torch.tensor(v) for k, v in data["weights"].items()})
    return model, [torch.tensor(value, dtype=torch.float32) for value in data["inputs"]], data


def test_upstream_attention_parity_and_padding():
    model, inputs, data = fixtures()
    h, f, g = inputs
    nodes = torch.ones(h.shape[:2], dtype=torch.bool)
    actual = model(h, f, g, nodes)
    for result, expected in zip(actual, data["outputs"], strict=True):
        torch.testing.assert_close(result, torch.tensor(expected), atol=2e-6, rtol=2e-6)
    padded = torch.tensor([[True, True, True, False]])
    extended = model(
        F.pad(h, (0, 0, 0, 1), value=5), F.pad(f, (0, 0, 0, 1, 0, 1), value=7), g, padded
    )
    torch.testing.assert_close(extended[0][:, :3], actual[0])
    torch.testing.assert_close(extended[1][:, :3, :3], actual[1])
    torch.testing.assert_close(extended[2], actual[2])


def test_reference_pooling_degenerate_double_backward():
    x = torch.tensor(
        [
            [[2.0], [4.0], [9.0]],
            [[1.0], [8.0], [9.0]],
            [[3.0], [3.0], [3.0]],
            [[1.0], [2.0], [3.0]],
        ],
        requires_grad=True,
    )
    mask = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=torch.bool)
    stats = reference_statistics(x, mask)
    torch.testing.assert_close(
        stats,
        torch.tensor(
            [
                [3.0, 2.0, 4.0, 2.0**0.5],
                [1.0, 1.0, 1.0, 0.0],
                [3.0, 3.0, 3.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        ),
    )
    derivative = torch.autograd.grad(stats.square().sum(), x, create_graph=True)[0]
    assert derivative.isfinite().all()
    assert torch.autograd.grad(derivative.sum(), x)[0].isfinite().all()


def sample():
    c = torch.zeros(1, 5, 5)
    c[0, 0, 1] = c[0, 1, 0] = 1
    nodes = torch.tensor([[True, True, True, True, False]])
    return torch.ones(1, 5, 6), c, nodes


@pytest.mark.parametrize("backend", ["cpu", "mps"])
@pytest.mark.parametrize("variant", ["js-core", "js-extended"])
def test_reference_unrolled_and_permutation(backend, variant):
    if backend == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    torch.manual_seed(33)
    manager = DeviceManager({"accelerator": backend})
    x, c, nodes = manager.move(sample())
    model = manager.move(
        build_model(
            {
                **model_options(variant),
                "node_dim": 6,
                "hidden_dim": 12,
                "edge_hidden_dim": 8,
                "global_hidden_dim": 6,
                "num_heads": 3,
            },
            "ebt",
        )
    )
    action = Candidate(c, nodes)
    z = torch.zeros_like(action.mask, dtype=torch.float32, requires_grad=True)
    a = action.adjacency(z)
    p = [4, 2, 3, 0, 1]
    h, f, g = model.encoder(x, c, a, nodes)
    hp, fp, gp = model.encoder(x[:, p], c[:, p][:, :, p], a[:, p][:, :, p], nodes[:, p])
    torch.testing.assert_close(h[:, p], hp, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(f[:, p][:, :, p], fp, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(g, gp, atol=2e-5, rtol=2e-5)
    assert not h[:, 4].any() and not f[:, 4].any() and not f.diagonal(dim1=1, dim2=2).any()
    torch.testing.assert_close(f, f.transpose(1, 2))
    energy = model(x, c, a, nodes)
    torch.testing.assert_close(
        energy, model(x[:, p], c[:, p][:, :, p], a[:, p][:, :, p], nodes[:, p])
    )
    first = torch.autograd.grad(energy.sum(), z)[0]
    assert first.isfinite().all() and first[action.mask].abs().sum() > 0
    z, _ = refine(model, x, c, nodes, 3, 1.0, training=True, initial=z)
    assert z.isfinite().all() and (action.adjacency(z)[c.bool()] == 1).all()
    F.binary_cross_entropy_with_logits(z[action.mask], torch.ones_like(z[action.mask])).backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(grad.isfinite().all() for grad in gradients)
    assert model.encoder.edge_embedding[0].weight.grad.abs().sum() > 0


def test_core_tiny_overfit():
    torch.manual_seed(23)
    x, c, nodes = sample()
    x[0, :4, :4] = torch.eye(4)
    model = build_model(
        {
            **model_options("js-core"),
            "node_dim": 6,
            "hidden_dim": 8,
            "edge_hidden_dim": 4,
            "global_hidden_dim": 4,
            "num_layers": 1,
            "num_heads": 2,
        },
        "ebt",
    )
    pairs = Candidate(c, nodes)
    target = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0])
    initial = torch.zeros_like(pairs.mask, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    losses = []
    for _ in range(160):
        z, _ = refine(model, x, c, nodes, 3, 1.0, training=True, initial=initial)
        loss = F.binary_cross_entropy_with_logits(z[pairs.mask], target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    print(f"JS-Core tiny overfit: {losses[0]:.6f} -> {losses[-1]:.6f}")
    assert losses[-1] < losses[0] * 0.6


def test_homogeneous_path_star_cycle_discrimination():
    torch.manual_seed(47)
    adjacency = torch.zeros(3, 4, 4)
    for matrix, edges in zip(
        adjacency,
        (
            [(0, 1), (1, 2), (2, 3)],
            [(0, 1), (0, 2), (0, 3)],
            [(0, 1), (1, 2), (2, 3), (0, 3)],
        ),
        strict=True,
    ):
        for i, j in edges:
            matrix[i, j] = matrix[j, i] = 1
    x, nodes = torch.ones(3, 4, 4), torch.ones(3, 4, dtype=torch.bool)
    pairs = Candidate(adjacency, nodes)
    z = torch.zeros_like(pairs.mask, dtype=torch.float32, requires_grad=True)
    for variant in ("js-core", "js-edge-value", "js-structural"):
        model = build_model(model_options(variant), "ebt")
        candidate = pairs.adjacency(z)
        representation = model.encoder(x, adjacency, candidate, nodes)[0]
        energy = model(x, adjacency, candidate, nodes)
        first = torch.autograd.grad(energy.sum(), z)[0]
        assert first.isfinite().all()
        if variant == "js-core":
            torch.testing.assert_close(
                representation, representation[:, :1].expand_as(representation)
            )
            torch.testing.assert_close(energy[0], energy[1])
        else:
            assert not torch.allclose(representation[0, 0], representation[0, 1])
            assert first[0, pairs.mask[0]].std() > 1e-6


@pytest.mark.parametrize("kind", ["ebt", "baseline"])
def test_reference_predictions_ignore_target(kind):
    settings = {
        "model": {**model_options("js-core"), "node_dim": 6, "hidden_dim": 8, "num_heads": 2},
        "refinement": {"train_steps": 1, "inference_steps": [1], "step_size": 1.0, "init_std": 1.0},
    }
    predictor = LinkPrediction(settings, kind).eval().requires_grad_(False)
    x, context, nodes = sample()
    visible = {"x": x, "context": context, "nodes": nodes}
    torch.manual_seed(19)
    first = predictor.predict_step(visible, 0)
    torch.manual_seed(19)
    second = predictor.predict_step({**visible, "target": 1 - context}, 0)
    torch.testing.assert_close(first, second)
