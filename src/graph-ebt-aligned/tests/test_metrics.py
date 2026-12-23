"""Regression for pair weighting and nonconsecutive refinement budgets."""

import numpy as np
import torch
from graph_ebt_aligned.dynamics import TypedCandidate
from graph_ebt_aligned.metrics import analyze


def test_trajectory_deltas_identify_the_previous_capture_and_ce_ignores_empty_graphs():
    context = torch.zeros(2, 2, 2, dtype=torch.long)
    nodes = torch.tensor([[True, True], [True, False]])
    candidate = TypedCandidate(context, nodes)
    z = torch.zeros(2, 1, 5)
    record = {
        key: [z.clone()] for key in ("logits", "grad_logit", "grad_probability", "update", "noise")
    }
    states = {8: record | {"energy": [torch.zeros(2)]}, 4: record | {"energy": [torch.ones(2)]}}
    target = torch.tensor([[1], [0]])
    rows, graphs = analyze(states, candidate, (None, context, nodes), target, 0.0, 2)
    assert [row["step"] for row in rows] == [4, 8]
    assert [row["previous_captured_step"] for row in rows] == [None, 4]
    assert graphs[-1]["previous_captured_step"] == 4
    np.testing.assert_allclose(rows[-1]["masked_cross_entropy"], np.log(5), rtol=1e-6)


def test_shared_decoder_uses_presence_cutoff_and_preserves_mask():
    from graph_ebt_rwpe.completion import decode_bonds

    logits = np.array([[[1, 0, 0, 0, 0], [1, 0, 0, 2, 0], [0, 0, 0, 3, 0]]])
    mask = np.array([[True, True, False]])
    assert decode_bonds(logits, 0.0, mask).tolist() == [[1, 3, 0]]
    assert decode_bonds(logits, None, mask).tolist() == [[0, 0, 0]]


def test_restricted_checkpoint_reader_accepts_legacy_torch_version(tmp_path):
    from graph_ebt_aligned.training import read_aligned_checkpoint

    path = tmp_path / "legacy.ckpt"
    torch.save({"version": torch.__version__, "state_dict": {"weight": torch.ones(1)}}, path)
    result = read_aligned_checkpoint(path)
    assert result["version"] == torch.__version__
    torch.testing.assert_close(result["state_dict"]["weight"], torch.ones(1))
