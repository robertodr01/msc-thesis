import torch

from graph_energy.edits import candidates
from graph_energy.evaluate import first_edit_metrics


def test_first_edit_metrics_ignore_invalid_actions_and_allow_tied_optima():
    exact = torch.tensor([[[-1.0, -1.0, 1.0]], [[0.0, 1.0, -1.0]], [[0.0, 0.0, 0.0]]])
    score = torch.tensor([[[1.0, 0.0, 2.0]], [[1.0, 0.0, -5.0]], [[0.0, 0.0, 0.0]]])
    mask = torch.tensor([[[True, True, True]], [[True, True, False]], [[False, False, False]]])
    regret, improvable, beneficial = first_edit_metrics(exact, score, mask)
    assert regret.tolist() == [0, 1]
    assert improvable.tolist() == [True, False]
    assert beneficial.tolist() == [True, False]


def test_candidates_mask_padding_and_noops():
    atoms = torch.tensor([[6, 8, 0]])
    bonds = torch.tensor([[[0, 1, 0], [1, 0, 0], [0, 0, 0]]])
    _, _, _, _, mask = candidates(atoms, bonds)
    assert mask.sum().item() == 4
    assert mask[0, 0].tolist() == [True, False, True, True, True]
