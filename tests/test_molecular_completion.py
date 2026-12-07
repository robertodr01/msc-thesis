import numpy as np
import pytest
import torch
from torch.nn import functional as F

from graph_energy.data import LinkDataset, molecule_graph
from graph_energy.lightning_module import LinkPrediction
from graph_energy.molecular_reconstruction import choose_restarts, molecule_result
from graph_energy.refinement import CategoricalCandidate, existence_logits
from graph_energy.utils.device import DeviceManager


def settings(categorical):
    return {
        "seed": 42,
        "model": {
            "encoder": "joint_extended",
            "edge_aware_values": False,
            "structural_features": True,
            "activation": "relu",
            "global_pooling": "reference_statistics",
            "symmetrize_intermediate_edges": False,
            "global_energy": False,
            "hidden_dim": 8,
            "num_heads": 2,
            "num_layers": 1,
            "edge_hidden_dim": 4,
            "global_hidden_dim": 4,
        },
        "task": {
            "representation": "bond_types",
            "prediction": "categorical" if categorical else "binary",
        },
        "refinement": {"train_steps": 3, "inference_steps": [3], "step_size": 1.0, "init_std": 1.0},
        "training": {"learning_rate": 0.01, "weight_decay": 0.0},
    }


def sample(smiles="CC=CO"):
    return {
        k: v[None] for k, v in LinkDataset([molecule_graph(smiles, typed=True)], 0.2, 42)[0].items()
    }


@pytest.mark.parametrize("smiles,bond", [("CCO", 1), ("CC=O", 2), ("CC#N", 3), ("c1ccccc1", 4)])
def test_typed_data_keeps_split_and_observation_semantics(smiles, bond):
    old = LinkDataset([molecule_graph(smiles)], 0.3, 42)[0]
    new = LinkDataset([molecule_graph(smiles, typed=True)], 0.3, 42)[0]
    for name in ("x", "nodes", "target", "context", "prediction_mask"):
        torch.testing.assert_close(old[name], new[name])
    assert new["target_bonds"].eq(bond).any()
    assert not new["context_bonds"][~new["observed_mask"]].any()
    assert new["target_bond_onehot"].diagonal(dim1=0, dim2=1).sum() == 0
    torch.testing.assert_close(new["target_bonds"], new["target_bonds"].T)


def test_simplex_constraints_and_marginal():
    batch = sample()
    c = CategoricalCandidate(batch["context"], batch["nodes"], batch["context_bonds"], 5)
    z = c.initialize(1)
    adjacency = c.adjacency(z)
    torch.testing.assert_close(adjacency, adjacency.transpose(1, 2))
    torch.testing.assert_close(adjacency[c.unknown].sum(-1), torch.ones(int(c.unknown.sum())))
    observed = batch["observed_mask"]
    torch.testing.assert_close(adjacency.argmax(-1)[observed], batch["context_bonds"][observed])
    torch.testing.assert_close(existence_logits(z).sigmoid(), 1 - z.softmax(-1)[..., 0])
    assert not z[~c.mask].any()
    assert not adjacency.diagonal(dim1=1, dim2=2).any()


@pytest.mark.parametrize("backend", ["cpu", "mps"])
@pytest.mark.parametrize("categorical", [False, True])
def test_unroll_and_target_isolation(backend, categorical):
    if backend == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    torch.manual_seed(8)
    manager = DeviceManager({"accelerator": backend})
    module = manager.move(LinkPrediction(settings(categorical)))
    batch = manager.move(sample())
    loss = module.loss(batch, training=True)
    loss.backward()
    grad = module.model.encoder.edge_embedding[0].weight.grad
    assert grad.isfinite().all() and grad.abs().sum() > 0
    torch.manual_seed(10)
    outputs = module.predict_step(batch, 0)
    torch.manual_seed(10)
    changed = module.predict_step(
        {**batch, "target_bonds": torch.zeros_like(batch["target_bonds"])}, 0
    )
    torch.testing.assert_close(outputs, changed)


@pytest.mark.parametrize("categorical", [False, True])
def test_fixed_example_overfit(categorical):
    torch.manual_seed(53)
    module = LinkPrediction(settings(categorical))
    batch = sample()
    c = module.decoder(batch["context"], batch["nodes"], batch["context_bonds"])
    batch["initial_logits"] = c.initialize(0.1)
    optim = module.configure_optimizers()
    losses = []
    for _ in range(100):
        loss = module.loss(batch, training=True)
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(float(loss.detach()))
    print(f"categorical={categorical}: {losses[0]:.6f} -> {losses[-1]:.6f}")
    assert losses[-1] < losses[0] * 0.6


def test_rdkit_completion_results():
    benzene = molecule_graph("c1ccccc1", typed=True)[1][:6, :6].numpy()
    assert molecule_result([6] * 6, benzene) == ("c1ccccc1", True, None)
    assert molecule_result([6, 6], np.zeros((2, 2), dtype=int)) == ("C.C", False, None)
    bad = np.zeros((6, 6), dtype=int)
    bad[0, 1:] = bad[1:, 0] = 1
    smiles, connected, error = molecule_result([6] * 6, bad)
    assert smiles is None and connected and error
    result = choose_restarts([3, 2, 1], [4, 0, 2], [False, True, False], 0)
    assert (
        result["energy"] == 2 and result["oracle_target"] == result["oracle_valid_connected"] == 1
    )


@pytest.mark.parametrize("categorical", [False, True])
def test_direct_masked_loss_and_symmetry(categorical):
    module = LinkPrediction(settings(categorical), "baseline")
    batch = sample("CC=COF")
    x, context, nodes, observed = (batch[key] for key in ("x", "context", "nodes", "context_bonds"))
    decoder = module.decoder(context, nodes, observed)
    logits = module.model.direct_logits(x, context, nodes, observed)
    torch.testing.assert_close(logits, logits.transpose(1, 2))
    packed = logits[:, decoder.i, decoder.j][decoder.mask]
    target = batch["target_bonds" if categorical else "target"]
    expected = target[:, decoder.i, decoder.j][decoder.mask]
    loss = (
        F.cross_entropy(packed, expected)
        if categorical
        else F.binary_cross_entropy_with_logits(packed, expected)
    )
    torch.testing.assert_close(module.loss(batch, training=True), loss)
