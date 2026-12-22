import torch
from graph_ebt_rwpe.data import molecule_graph
from graph_ebt_rwpe.lightning_module import LinkPrediction
from graph_ebt_rwpe.refinement import Candidate
from graph_ebt_rwpe.reranking import proposals


def test_typed_proposer_uses_only_observed_graph():
    x, target, nodes = (t[None] for t in molecule_graph("CC=C", max_nodes=4, typed=True))
    context = target.clone()
    context[:, 1, 2] = context[:, 2, 1] = 0
    config = {
        "data": {"typed": True},
        "model": {"hidden_dim": 8, "num_layers": 1, "num_heads": 2},
        "rwpe": {"mode": "context"},
        "seed": 42,
    }
    proposer = LinkPrediction(config, kind="baseline")
    candidate = Candidate(context, nodes)
    scores = proposer.predict_edges(x, context, nodes)
    assert scores.shape == (*candidate.mask.shape, 5)
    packed_target = target[:, candidate.i, candidate.j]
    torch.nn.functional.cross_entropy(
        scores[candidate.mask], packed_target[candidate.mask]
    ).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in proposer.parameters())
    initial_graph = candidate.adjacency(scores)
    torch.testing.assert_close(initial_graph, initial_graph.transpose(1, 2))
    torch.testing.assert_close(initial_graph[0, 0, 1], torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]))


def test_shared_proposal_pool_includes_threshold_and_map():
    logits = torch.tensor([[[2.0, 1.0, 1.0, 1.0, 1.0], [7.0, 1.0, 1.0, 1.0, 1.0]]])
    a, scores = proposals(logits, 0.0, 8, torch.Generator().manual_seed(7))
    b, _ = proposals(logits, 0.0, 8, torch.Generator().manual_seed(7))
    assert a.shape == (1, 2, 8)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[..., 0], torch.tensor([[1, 0]]))
    torch.testing.assert_close(a[..., 1], scores.argmax(-1))
