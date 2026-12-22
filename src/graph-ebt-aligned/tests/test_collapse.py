import torch
from graph_ebt_aligned.collapse import graph_rows, pair_transition
from graph_ebt_aligned.dynamics import State


def test_corrections_and_spoils_exclude_observed_pairs():
    target = torch.tensor([[0, 1, 2, 1]])
    before = torch.tensor([[1, 1, 2, 0]])
    after = torch.tensor([[0, 0, 2, 1]])
    mask = torch.tensor([[True, True, True, False]])
    result = pair_transition(before, after, target, mask)
    assert result["changed"].sum() == 2
    assert result["corrected"].tolist() == [[True, False, False, False]]
    assert result["spoiled"].tolist() == [[False, True, False, False]]


def test_no_update_has_no_kl_drift_or_class_changes():
    logits = torch.tensor([[[7.0, 2.0, 1.0, 0.0, 0.0], [1.0, 7.0, 0.0, 0.0, 0.0]]])
    zero = torch.zeros_like(logits)
    state = State(logits, torch.tensor([2.0]), zero, zero, zero, zero)
    target = torch.tensor([[0, 1]])
    mask = torch.tensor([[True, True]])
    rows = graph_rows({0: state, 1: state}, target, mask, cutoff=0.0)
    aggregate, pairs = rows[1]
    assert aggregate["mean_kl"][0] == 0
    assert aggregate["errors"][0] == 0
    assert "outgoing_update_norm" not in aggregate
    assert not pairs["changed"].any()
    assert pairs["gradient_ce_cosine"].isnan().all()
