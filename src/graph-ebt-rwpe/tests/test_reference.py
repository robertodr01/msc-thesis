from copy import deepcopy
from pathlib import Path

import lightning.pytorch as pl
import pytest
import torch
import yaml
from graph_ebt_rwpe.data import LinkDataset, molecule_graph, prediction_mask
from graph_ebt_rwpe.lightning_module import LinkPrediction
from graph_ebt_rwpe.models.transformer import GraphEnergyTransformer
from graph_ebt_rwpe.refinement import Candidate, refine
from torch.utils.data import DataLoader


def fixture_graph():
    return molecule_graph("[H]C([H])([H])CO", max_nodes=5)


def test_graph_and_prediction_mask():
    x, target, nodes = fixture_graph()
    assert nodes.sum() == 3
    assert x[:3].argmax(1).tolist() == [0, 0, 2]
    assert target.sum() == 4
    batch = LinkDataset([(x, target, nodes)], 0.2, seed=42)
    sample = batch[0]
    context = sample["context"]
    mask = prediction_mask(context, nodes)
    assert torch.equal(context, batch[0]["context"])
    assert torch.equal(context, context.T)
    assert target[mask].sort().values.tolist() == [0, 1]
    assert not (mask & context.bool()).any()
    assert not mask.tril().any()
    assert batch.class_counts() == {"positive": 1, "negative": 1}
    assert not mask.diagonal().any()
    assert not mask[3:].any() and not mask[:, 3:].any()
    assert not (~target.bool() & context.bool()).any()


def test_quadratic_descent_and_constraints():
    x, target, nodes = fixture_graph()
    sample = LinkDataset([(x, target, nodes)], 0.2, seed=42)[0]
    x, context, nodes = x[None], sample["context"][None], nodes[None]
    candidate = Candidate(context, nodes)
    initial = torch.zeros_like(candidate.mask, dtype=torch.float32)

    def quadratic(x, context, adjacency, nodes):
        return (adjacency[:, 0, 2] - 0.8).square()

    z, history = refine(quadratic, x, context, nodes, 12, 1.0, initial=initial, capture=range(13))
    adj = candidate.adjacency(z)
    assert torch.equal(adj, adj.transpose(1, 2))
    assert (adj[context.bool()] == 1).all()
    assert not adj[:, 3:].any() and not adj.diagonal(dim1=1, dim2=2).any()
    assert abs(adj[0, 0, 2] - 0.8) < 0.1
    energies = torch.cat([entry[1] for entry in history.values()])
    assert (energies.diff() <= 0).all()
    assert (z[~candidate.mask] == initial[~candidate.mask]).all()


@pytest.mark.parametrize("backend", ["cpu", "mps"])
def test_invariance_and_outer_gradient(backend):
    if backend == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    torch.manual_seed(4)
    x, target, nodes = (t[None].to(backend) for t in fixture_graph())
    context = torch.zeros_like(target)
    model = GraphEnergyTransformer(hidden_dim=16, num_heads=2, num_layers=1).to(backend)
    candidate = Candidate(context, nodes)
    initial = candidate.initialize(1)
    adjacency = candidate.adjacency(initial)
    p = torch.tensor([2, 4, 1, 0, 3], device=x.device)
    energy = model(x, context, adjacency, nodes)
    padding = ~nodes
    dirty_x = torch.where(padding[..., None], 10.0, x)
    dirty_edges = torch.where(padding[:, :, None] | padding[:, None, :], 1.0, adjacency)
    torch.testing.assert_close(energy, model(dirty_x, context, dirty_edges, nodes))
    torch.testing.assert_close(
        energy,
        model(x[:, p], context[:, p][:, :, p], adjacency[:, p][:, :, p], nodes[:, p]),
        atol=1e-5,
        rtol=1e-5,
    )
    before = deepcopy(model.state_dict())
    _, trajectory = refine(model, x, context, nodes, 2, 1, initial=initial, capture={0})
    assert trajectory[0][2].item() > 0
    for key, value in model.state_dict().items():
        assert torch.equal(before[key], value)
    z, _ = refine(model, x, context, nodes, 3, 1, initial=initial, training=True)
    labels = target[:, candidate.i, candidate.j]
    torch.nn.functional.binary_cross_entropy_with_logits(
        z[candidate.mask], labels[candidate.mask]
    ).backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(grad.isfinite().all() for grad in gradients)
    assert any(grad.abs().sum() > 0 for grad in gradients)


@pytest.mark.parametrize("smiles", [("CCO",), ("CCO", "CCN", "CCF")])
def test_lightning_overfits_fixed_batch_and_runs_eval(smiles):
    config = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs/qm9_rwpe.yaml").read_text()
    )
    config["model"].update(hidden_dim=8, num_heads=2, num_layers=1)
    config["training"]["learning_rate"] = 0.01
    config["refinement"].update(train_steps=2, step_size=2.0)
    pl.seed_everything(11)
    samples = []
    for text in smiles:
        sample = LinkDataset([molecule_graph(text, max_nodes=5)], 0.2, seed=19)[0]
        # Keep the terminal bond visible. The hidden positive joins two carbons.
        sample["context"][0, 1] = sample["context"][1, 0] = 0
        sample["context"][1, 2] = sample["context"][2, 1] = 1
        sample["observed_mask"] = sample["context"].bool()
        sample["prediction_mask"] = prediction_mask(sample["context"], sample["nodes"])
        candidate = Candidate(sample["context"][None], sample["nodes"][None])
        sample["initial_logits"] = candidate.initialize(1.0, torch.Generator().manual_seed(11))[0]
        samples.append(sample)
    loader = DataLoader(samples, batch_size=len(samples))
    model = LinkPrediction(config)
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=160,
        inference_mode=False,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    initial = trainer.validate(model, loader, verbose=False)[0]["val_bce"]
    trainer.fit(model, loader, loader)
    final = trainer.validate(model, loader, verbose=False)[0]["val_bce"]
    print(f"Fixed corruption and logits, {len(smiles)} molecule(s): {initial:.6f} -> {final:.6f}")
    assert final < initial * 0.7
    assert trainer.test(model, loader, verbose=False)[0]["test_bce"] < 1
    target_free = DataLoader(
        [{key: sample[key] for key in ("x", "context", "nodes")} for sample in samples],
        batch_size=len(samples),
    )
    assert trainer.predict(model, target_free)[0].shape == (len(smiles), 5, 5)


def test_outer_bce_uses_refined_logits_and_original_target(monkeypatch):
    config = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs/qm9_rwpe.yaml").read_text()
    )
    model = LinkPrediction(config)
    batch = next(iter(DataLoader(LinkDataset([fixture_graph()], 0.2, seed=42))))
    candidate = Candidate(batch["context"], batch["nodes"])
    clean = batch["target"][:, candidate.i, candidate.j]
    logits = (clean * 2 - 1) * 3
    monkeypatch.setattr(model, "predict_edges", lambda *args, **kwargs: logits)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[candidate.mask], clean[candidate.mask]
    )
    corrupted = batch["context"][:, candidate.i, candidate.j][candidate.mask]
    wrong = torch.nn.functional.binary_cross_entropy_with_logits(logits[candidate.mask], corrupted)
    torch.testing.assert_close(model.loss(batch, training=True), expected)
    assert expected < wrong
