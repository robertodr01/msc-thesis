import pytest
import torch
from torch.nn import functional as F

from graph_energy.models.joint_transformer import JointGraphEnergyTransformer
from graph_energy.models.selection import VARIANTS, build_model, model_options
from graph_energy.models.structural_features import StructuralFeatureEncoder, masked_statistics
from graph_energy.refinement import Candidate, refine
from graph_energy.utils.device import DeviceManager


def graph(n, edges):
    result = torch.zeros(1, n, n)
    for i, j in edges:
        result[:, i, j] = result[:, j, i] = 1
    return result


def test_structural_statistics_and_weighted_triangle():
    path = graph(4, [(0, 1), (1, 2), (2, 3)])
    triangle = graph(4, [(0, 1), (1, 2), (2, 0)]) * 0.5
    nodes = torch.tensor([[True, True, True, False]])
    sx, se, sg = StructuralFeatureEncoder()(path, triangle, nodes)
    torch.testing.assert_close(sx[0, :, 0], torch.tensor([1.0, 2.0, 1.0, 0.0]))
    torch.testing.assert_close(sx[0, :, 3], torch.tensor([0.125, 0.125, 0.125, 0.0]))
    torch.testing.assert_close(sg[0], torch.tensor([3.0, 2.0, 1.5, 0.0, 0.125]))
    assert se[0, 0, 2, 2] == 1
    assert not se.diagonal(dim1=1, dim2=2).any()
    assert not se[:, 3].any()
    values = torch.tensor([[[1.0], [3.0], [99.0]], [[8.0], [8.0], [8.0]]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    torch.testing.assert_close(
        masked_statistics(values, mask), torch.tensor([[2.0, 1.0], [0.0, 0.0]])
    )


@pytest.mark.parametrize("backend", ["cpu", "mps"])
def test_joint_properties_and_double_backward(backend):
    if backend == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    torch.manual_seed(7)
    manager = DeviceManager({"accelerator": backend})
    x, c, nodes = manager.move(
        (
            torch.randn(1, 6, 7),
            graph(6, [(0, 1), (1, 2)]),
            torch.tensor([[True, True, True, True, True, False]]),
        )
    )
    model = manager.move(
        JointGraphEnergyTransformer(
            node_dim=7, hidden_dim=12, edge_hidden_dim=8, global_hidden_dim=6, num_heads=3
        )
    )
    pairs = Candidate(c, nodes)
    initial = torch.zeros(pairs.mask.shape, device=x.device, requires_grad=True)
    a = pairs.adjacency(initial)
    sx, _, _ = model.encoder.structural_features(c, a, nodes)
    assert torch.autograd.grad(sx.sum(), initial, retain_graph=True)[0].abs().sum() > 0
    h, f, g = model.encoder(x, c, a, nodes)
    assert not h[:, 5].any() and not f[:, 5].any() and not f.diagonal(dim1=1, dim2=2).any()
    torch.testing.assert_close(f, f.transpose(1, 2))
    permutation = [3, 5, 1, 0, 4, 2]
    xp, cp, ap, np_ = (
        x[:, permutation],
        c[:, permutation][:, :, permutation],
        a[:, permutation][:, :, permutation],
        nodes[:, permutation],
    )
    hp, fp, gp = model.encoder(xp, cp, ap, np_)
    torch.testing.assert_close(hp, h[:, permutation], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(fp, f[:, permutation][:, :, permutation], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(gp, g, atol=2e-5, rtol=2e-5)
    energy = model(x, c, a, nodes)
    torch.testing.assert_close(energy, model(xp, cp, ap, np_), atol=2e-5, rtol=2e-5)
    grad = torch.autograd.grad(energy.sum(), initial)[0]
    assert grad.isfinite().all() and grad[pairs.mask].abs().sum() > 0
    z, _ = refine(model, x, c, nodes, 3, 1.0, training=True, initial=initial)
    assert z.isfinite().all() and (pairs.adjacency(z)[c.bool()] == 1).all()
    F.binary_cross_entropy_with_logits(z[pairs.mask], torch.ones_like(z[pairs.mask])).backward()
    weight = model.encoder.node_embedding[0].weight
    assert weight.grad.isfinite().all() and weight.grad.abs().sum() > 0


def test_original_and_joint_homogeneous_nodes():
    torch.manual_seed(3)
    path = graph(4, [(0, 1), (1, 2), (2, 3)])
    star = graph(4, [(0, 1), (0, 2), (0, 3)])
    x = torch.ones(1, 4, 4)
    nodes = torch.ones(1, 4, dtype=torch.bool)
    legacy = build_model({}, "ebt")
    build_model(model_options("e1"), "ebt").load_state_dict(legacy.state_dict())
    torch.testing.assert_close(
        legacy.encoder(x, path, path, nodes)[0], legacy.encoder(x, star, star, nodes)[0]
    )
    joint = build_model(model_options("js-full"), "ebt")
    assert not torch.allclose(
        joint.encoder(x, path, path, nodes)[0], joint.encoder(x, star, star, nodes)[0]
    )
    pairs = Candidate(path, nodes)
    initial = torch.zeros_like(pairs.mask, dtype=torch.float32, requires_grad=True)
    energy = joint(x, path, pairs.adjacency(initial), nodes)
    gradient = torch.autograd.grad(energy.sum(), initial)[0]
    assert gradient[pairs.mask].std() > 1e-6


@pytest.mark.parametrize("variant", VARIANTS)
def test_presets(variant):
    model = build_model(model_options(variant), "ebt")
    c = graph(3, [(0, 1)])
    assert model(torch.ones(1, 3, 4), c, c, torch.ones(1, 3, dtype=torch.bool)).shape == (1,)


def test_tiny_overfit():
    torch.manual_seed(8)
    c = graph(4, [(0, 1), (1, 2), (2, 3)])
    target = c + graph(4, [(0, 3)])
    x, nodes = torch.ones(1, 4, 4), torch.ones(1, 4, dtype=torch.bool)
    model = JointGraphEnergyTransformer(
        hidden_dim=8, edge_hidden_dim=4, global_hidden_dim=4, num_heads=2, num_layers=1
    )
    pairs = Candidate(c, nodes)
    initial = torch.zeros_like(pairs.mask, dtype=torch.float32)
    expected = target[:, pairs.i, pairs.j][pairs.mask]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    losses = []
    for _ in range(75):
        z, _ = refine(model, x, c, nodes, 3, 1.0, training=True, initial=initial)
        loss = F.binary_cross_entropy_with_logits(z[pairs.mask], expected)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    print(f"JS tiny overfit: {losses[0]:.6f} -> {losses[-1]:.6f}")
    assert losses[-1] < losses[0] * 0.25
