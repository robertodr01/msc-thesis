"""Numerical, architectural, and training checks for the isolated experiment."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from graph_ebt_rwpe.data import LinkDataset, molecule_graph
from graph_ebt_rwpe.diagnostics import component_stats, decompose_gradient, energy_landscape
from graph_ebt_rwpe.experiment import DEFAULT_CONFIG, variant_config
from graph_ebt_rwpe.lightning_module import LinkPrediction
from graph_ebt_rwpe.models.rwpe import random_walk_pe
from graph_ebt_rwpe.models.transformer import GraphEnergyTransformer
from graph_ebt_rwpe.refinement import Candidate, refine
from graph_ebt_rwpe.utils.device import DeviceManager

REFERENCE = "07ccbfe22d0a09fe9f6a2971c0f8253beab75016"
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def batch():
    sample = LinkDataset([molecule_graph("CCCO", max_nodes=5)], 0.2, seed=3)[0]
    return {key: value[None] for key, value in sample.items()}


def model_for(mode, detach=False):
    return GraphEnergyTransformer(
        12, num_layers=1, num_heads=2, rwpe=dict(mode=mode, walk_length=4, detach=detach)
    )


@pytest.mark.parametrize(
    ("n", "edges", "diagonals"),
    [
        (3, [(0, 1, 1), (1, 2, 1)], [[0, 0.5, 0, 0.5], [0, 1, 0, 1], [0, 0.5, 0, 0.5]]),
        (3, [(0, 1, 2), (1, 2, 1)], [[0, 2 / 3, 0, 2 / 3], [0, 1, 0, 1], [0, 1 / 3, 0, 1 / 3]]),
        (3, [(0, 1, 1), (1, 2, 1), (0, 2, 1)], [[0, 0.5, 0.25, 0.375]] * 3),
        (5, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)], [[0, 0.5, 0, 0.5]] * 4 + [[0, 0, 0, 0]]),
    ],
)
def test_analytic(n, edges, diagonals):
    adjacency = torch.eye(n + 1)[None].repeat(2, 1, 1)
    adjacency[:, :, -1] = adjacency[:, -1, :] = 9
    for i, j, weight in edges:
        adjacency[:, i, j] = adjacency[:, j, i] = weight
    nodes = torch.arange(n + 1)[None].expand(2, -1) < n
    expected = torch.tensor([*diagonals, [0, 0, 0, 0]]).expand(2, -1, -1)
    torch.testing.assert_close(random_walk_pe(adjacency, nodes, 4), expected)
    p = torch.arange(n, -1, -1)
    torch.testing.assert_close(
        random_walk_pe(adjacency[:, p][:, :, p], nodes[:, p], 4), expected[:, p]
    )


def test_gradcheck_and_double_backward():
    adjacency = (0.1 + torch.rand(2, 3, 3, dtype=torch.double)).requires_grad_()
    nodes = torch.tensor([[True, True, True], [True, True, False]])

    def encoding(a):
        return random_walk_pe(a, nodes, 4)

    assert torch.autograd.gradcheck(encoding, (adjacency,))
    assert torch.autograd.gradgradcheck(encoding, (adjacency,))


@pytest.mark.parametrize("backend", ["cpu", "cuda", "mps"])
@pytest.mark.parametrize("mode", ["context", "candidate", "detached", "hybrid", "matched"])
def test_energy_invariance_and_outer_backward(batch, backend, mode):
    if backend != "cpu" and not getattr(DeviceManager, f"{backend}_available")():
        pytest.skip(f"{backend} unavailable")
    torch.manual_seed(4)
    x, context, nodes, target = (batch[k].to(backend) for k in ("x", "context", "nodes", "target"))
    c = Candidate(context, nodes)
    z = c.initialize(1)
    adjacency = c.adjacency(z)
    model = model_for("candidate" if mode == "detached" else mode, mode == "detached").to(backend)
    p = torch.tensor([4, 2, 0, 3, 1], device=x.device)
    energy = model(x, context, adjacency, nodes)
    torch.testing.assert_close(
        energy,
        model(x[:, p], context[:, p][:, :, p], adjacency[:, p][:, :, p], nodes[:, p]),
        atol=1e-5,
        rtol=1e-5,
    )
    pad = ~(nodes[:, :, None] & nodes[:, None, :])
    torch.testing.assert_close(
        energy,
        model(
            x.masked_fill(~nodes[..., None], 5),
            context.masked_fill(pad, 9),
            adjacency.masked_fill(pad, 9),
            nodes,
        ),
    )
    refined, _ = refine(model, x, context, nodes, 3, 1, training=True, initial=z)
    labels = target[:, c.i, c.j]
    torch.nn.functional.binary_cross_entropy_with_logits(refined[c.mask], labels[c.mask]).backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(g.isfinite().all() for g in gradients)
    for name in ("rwpe_context", "rwpe_candidate", "atomic_projection"):
        if hasattr(model.encoder, name):
            assert sum(p.grad.abs().sum() for p in getattr(model.encoder, name).parameters()) > 0
    adj = c.adjacency(refined)
    assert torch.equal(adj, adj.transpose(-1, -2))
    assert torch.equal(adj[context.bool()], context[context.bool()])
    assert not adj[pad].any()
    assert not adj.diagonal(dim1=-1, dim2=-2).any()


def test_detach_and_decomposition(batch):
    x, context, nodes, target = (batch[k] for k in ("x", "context", "nodes", "target"))
    c = Candidate(context, nodes)
    initial = c.initialize(1).requires_grad_()
    model = model_for("candidate").eval()
    detached = model_for("candidate", True).eval()
    detached.load_state_dict(model.state_dict())
    a = c.adjacency(initial)
    full_energy, detached_energy = (m(x, context, a, nodes) for m in (model, detached))
    torch.testing.assert_close(full_energy, detached_energy, atol=0, rtol=0)
    full = torch.autograd.grad(full_energy.sum(), initial, retain_graph=True)[0]
    stopped = torch.autograd.grad(detached_energy.sum(), initial)[0]
    total, direct, structural = decompose_gradient(model, x, context, nodes, c, initial)
    torch.testing.assert_close(total, full)
    torch.testing.assert_close(direct, stopped)
    torch.testing.assert_close(total, direct + structural)
    assert structural[c.mask].abs().max() > 0
    assert not structural[~c.mask].any()
    zero = np.zeros(2)
    stats = component_stats(zero, zero, zero, np.array([0, 1]), np.ones(2, dtype=bool))
    assert stats["component_cosine"] is None
    assert stats["direct_positive_near_zero"] == 1
    for _, _, z, _ in energy_landscape(model, x, context, nodes, c, initial, target[:, c.i, c.j]):
        assert z.isfinite().all()
        assert c.adjacency(z)[context.bool()].eq(1).all()


@pytest.mark.parametrize(
    "variant", ["none", "context", "candidate", "detached", "hybrid", "matched"]
)
def test_labels_never_enter_prediction(batch, variant, monkeypatch):
    cfg = variant_config(
        yaml.safe_load((ROOT / DEFAULT_CONFIG).read_text()), variant, 42, smoke=True
    )
    module = LinkPrediction(cfg).eval()
    x, context, nodes = (batch[k] for k in ("x", "context", "nodes"))
    initial = Candidate(context, nodes).initialize(1)
    original = module.predict_edges
    trace = []

    def track(*args, **kwargs):
        logits, history = refine(
            module.model, *args, 3, 1, initial=kwargs["initial"], capture=range(4)
        )
        trace.append(torch.stack([torch.stack((h[0], h[4])) for h in history.values()]))
        return logits

    monkeypatch.setattr(module, "predict_edges", track)
    loss = module.loss(dict(batch, initial_logits=initial), training=False)
    other = batch["target"].clone()
    c = Candidate(context, nodes)
    other[:, c.i, c.j] = 1 - other[:, c.i, c.j]
    altered = module.loss(dict(batch, target=other, initial_logits=initial), training=False)
    torch.testing.assert_close(trace[0], trace[1], atol=0, rtol=0)
    assert loss != altered
    torch.testing.assert_close(original(x, context, nodes, initial=initial), trace[0][-1, 0])


def test_reference_commit_equivalence(batch):
    def reference(path):
        source = subprocess.check_output(
            ["git", "show", f"{REFERENCE}:src/graph_energy/{path}"], cwd=ROOT, text=True
        )
        namespace = {}
        exec(source.replace("from graph_energy.data", "from graph_ebt_rwpe.data"), namespace)
        return namespace

    ref_model = reference("models/transformer.py")["GraphEnergyTransformer"]
    ref_refine = reference("refinement.py")["refine"]
    x, context, nodes = (batch[k] for k in ("x", "context", "nodes"))
    torch.manual_seed(42)
    original = ref_model(12, num_layers=1, num_heads=2)
    torch.manual_seed(42)
    actual = model_for("none")
    assert set(actual.state_dict()) == set(original.state_dict())
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, actual.state_dict()[key], atol=0, rtol=0)
    for mode in ("context", "candidate", "hybrid", "matched"):
        torch.manual_seed(42)
        added = model_for(mode)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(value, added.state_dict()[key], atol=0, rtol=0)
    initial = Candidate(context, nodes).initialize(1)
    inputs = (x, context, nodes, 3, 1)
    expected, ref_history = ref_refine(original, *inputs, initial=initial, capture=range(4))
    got, history = refine(actual, *inputs, initial=initial, capture=range(4))
    torch.testing.assert_close(got, expected, atol=0, rtol=0)
    for step in history:
        for index in (0, 1, 2, 4):
            torch.testing.assert_close(
                history[step][index], ref_history[step][index], atol=0, rtol=0
            )


def test_dynamic_fixed_batch_overfit(batch):
    torch.manual_seed(11)
    cfg = variant_config(
        yaml.safe_load((ROOT / DEFAULT_CONFIG).read_text()), "candidate", 11, smoke=True
    )
    cfg["model"].update(hidden_dim=12)
    cfg["training"].update(learning_rate=0.01)
    module = LinkPrediction(cfg)
    batch["initial_logits"] = Candidate(batch["context"], batch["nodes"]).initialize(1)
    optimizer = module.configure_optimizers()
    initial_loss = module.loss(batch, training=True).item()
    for _ in range(100):
        optimizer.zero_grad()
        loss = module.loss(batch, training=True)
        loss.backward()
        optimizer.step()
    assert module.loss(batch, training=False).item() < initial_loss * 0.65
