import pytest
import torch

from graph_ebt_gm.losses import MatchingConfig, field_target, interpolate, masked_mse
from graph_ebt_gm.model import GradientMatchingEBT
from graph_energy.lightning_module import LinkPrediction
from graph_energy.refinement import Candidate, refine
from graph_energy.utils.device import DeviceManager


def fixture():
    x = torch.eye(4)[None]
    context = torch.zeros(1, 4, 4)
    context[:, 0, 1] = context[:, 1, 0] = 1
    nodes = torch.tensor([[True, True, True, False]])
    target = context.clone()
    target[:, 1, 2] = target[:, 2, 1] = 1
    config = {
        "seed": 42,
        "model": {"hidden_dim": 8, "num_layers": 1, "num_heads": 2},
        "refinement": {"train_steps": 1, "step_size": 0.5, "init_std": 1.0},
        "training": {"learning_rate": 0.01, "weight_decay": 0.0},
    }
    init = torch.zeros_like(Candidate(context, nodes).mask, dtype=x.dtype)
    return config, dict(x=x, context=context, nodes=nodes, target=target, initial_logits=init)


def test_interpolation_and_masked_reduction():
    initial, target = torch.tensor([[1.0, 2.0]]), torch.tensor([[4.0, -4.0]])
    torch.testing.assert_close(interpolate(initial, target, torch.zeros(1, 1)), initial)
    torch.testing.assert_close(interpolate(initial, target, torch.ones(1, 1)), target)
    torch.testing.assert_close(field_target("transport", initial, target, target), target - initial)
    assert not field_target("residual", initial, target, target).any()
    pred = torch.tensor([[2.0, 4.0, 99.0], [1.0, 99.0, 99.0], [99.0, 99.0, 99.0]])
    mask = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
    labels = torch.tensor([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    assert masked_mse(pred, torch.zeros_like(pred), mask, labels, "class_balanced") == 5.5
    with pytest.raises(ValueError):
        MatchingConfig(gradient_matching_mode="transport", state_sampling=("target",))


def test_quadratic_residual_field():
    _, batch = fixture()
    x, c, n = (batch[k] for k in ("x", "context", "nodes"))
    decoder = Candidate(c, n)
    goal = torch.tensor([[0.0, 4.0, 0.0, -4.0, 0.0, 0.0]])

    def quadratic(_, context, adjacency, nodes):
        probs = adjacency[:, decoder.i, decoder.j].masked_fill(~decoder.mask, 0.5)
        return 0.5 * ((probs.logit() - goal).square() * decoder.mask).sum(1)

    final, trace = refine(
        quadratic,
        x,
        c,
        n,
        2,
        0.5,
        initial=batch["initial_logits"],
        capture=[0, 1, 2],
        decoder=decoder,
    )
    torch.testing.assert_close(-trace[0][4], goal)
    torch.testing.assert_close(final, 0.75 * goal)


def test_disabled_is_baseline_and_predictions_ignore_target():
    cfg, batch = fixture()
    old = LinkPrediction(cfg)
    new = GradientMatchingEBT(cfg)
    new.load_state_dict(old.state_dict())
    torch.testing.assert_close(new.loss(batch, True), old.loss(batch, True), rtol=0, atol=0)
    x, c, n = (batch[k] for k in ("x", "context", "nodes"))
    # Inference's public inputs contain only observable tensors and initial logits.
    fixed = new.predict_edges(x, c, n, initial=batch["initial_logits"])
    batch["target"].fill_(0)
    torch.testing.assert_close(fixed, new.predict_edges(x, c, n, initial=batch["initial_logits"]))


@pytest.mark.parametrize("backend", ["cpu", "mps"])
def test_energy_parameter_gradients_and_tiny_overfit(backend):
    if backend == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    torch.manual_seed(42)
    cfg, batch = fixture()
    cfg["gradient_matching"] = {
        "gradient_matching_mode": "residual",
        "lambda_gm": 1.0,
        "lambda_ebt": 0.0,
        "state_sampling": ["initial", "perturbed"],
    }
    manager = DeviceManager({"accelerator": backend})
    module = manager.move(GradientMatchingEBT(cfg))
    batch = manager.move(batch)
    optim = module.configure_optimizers()
    losses = []
    for _ in range(35 if backend == "cpu" else 2):
        loss = module.loss(batch, True)
        optim.zero_grad()
        loss.backward()
        grades = [p.grad for p in module.parameters() if p.grad is not None]
        assert all(g.isfinite().all() for g in grades)
        assert any(g.abs().sum() > 0 for g in grades)
        optim.step()
        losses.append(float(loss.detach()))
    if backend == "cpu":
        print(f"GM tiny overfit: {losses[0]:.4f} to {min(losses[-5:]):.4f}")
        assert min(losses[-5:]) < losses[0] * 0.75


def test_checkpoint_roundtrip_preserves_matching_rng(tmp_path):
    cfg, batch = fixture()
    cfg["gradient_matching"] = {
        "gradient_matching_mode": "residual",
        "lambda_gm": 0.1,
        "state_sampling": ["initial", "on_policy", "target"],
    }
    model = GradientMatchingEBT(cfg)
    model.components(batch)
    checkpoint = {"state_dict": model.state_dict(), "hyper_parameters": {"config": cfg}}
    model.on_save_checkpoint(checkpoint)
    path = tmp_path / "model.pt"
    torch.save(checkpoint, path)
    stored = torch.load(path, weights_only=False)
    restored = GradientMatchingEBT(**stored["hyper_parameters"])
    restored.load_state_dict(stored["state_dict"])
    restored.on_load_checkpoint(stored)
    expected = model.components(batch)
    actual = restored.components(batch)
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
