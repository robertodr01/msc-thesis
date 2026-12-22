import numpy as np
import torch
from graph_ebt_rwpe.completion import oracle_report
from graph_ebt_rwpe.ranking import matched_edits, ranking_loss


def test_matched_edits_preserve_confidence_and_observed_slots():
    logits = torch.tensor(
        [[[0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 4.0, 2.0, 3.0, 0.0], [4.0, 0.0, 1.0, 2.0, 3.0]]]
    )
    target = torch.tensor([[2, 0, 1]])
    mask = torch.tensor([[True, True, False]])
    pairs = matched_edits(logits.requires_grad_(), target, mask)
    for better, worse, valid in pairs.values():
        assert valid.tolist() == [True]
        assert not better.requires_grad
        torch.testing.assert_close(better[:, 2], logits[:, 2])
        torch.testing.assert_close(worse[:, 2], logits[:, 2])
        torch.testing.assert_close(
            better.sort(-1).values.flatten(1).sort(-1).values,
            worse.sort(-1).values.flatten(1).sort(-1).values,
        )
    better, worse, _ = pairs["connectivity"]

    def p(a):
        return a.softmax(-1)[..., 1:].sum(-1)

    assert p(better)[0, 0] > p(worse)[0, 0]
    torch.testing.assert_close(p(better).sum(1), p(worse).sum(1))
    better, worse, _ = pairs["bond_type"]
    torch.testing.assert_close(p(better), p(worse))
    assert better[0, 0, 2] > worse[0, 0, 2]


def test_ranking_loss_prefers_positive_gap_and_ignores_invalid_pairs():
    gap = torch.tensor([-1.0, 3.0, -15.0], requires_grad=True)
    loss = ranking_loss({"edit": (gap, torch.tensor([True, True, False]))}, margin=1.0)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(1.0))
    torch.testing.assert_close(gap.grad, torch.tensor([-0.5, 0.0, 0.0]))


def test_oracle_count_excludes_observed_edges_and_groups_missing_counts():
    arrays = {
        "logits_0": np.array([[10.0, 4.0, 1.0], [30.0, -3.0, -4.0]]),
        "target_0": np.array([[1, 1, 0], [1, 0, 0]]),
        "mask_0": np.array([[False, True, True], [False, True, True]]),
    }
    rows = oracle_report(arrays, 0.0)
    results = {(r["decoder"], r["missing_count"]): r for r in rows}
    assert results["oracle_count", "all"]["exact_match"] == 1
    assert results["oracle_count", 0]["bond_recall"] is None
    assert results["oracle_count", 1]["bond_recall"] == 1
    assert results["validation_threshold", 1]["extra_bonds"] == 1
