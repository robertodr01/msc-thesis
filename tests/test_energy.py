import torch

from graph_energy.edits import candidates
from graph_energy.energy import analytical_energy, exact_differences
from graph_energy.refinement import evaluate_analytical
from graph_energy.utils.device import DeviceManager


def test_false_stop_and_hybrid_verification(tmp_path):
    atoms = torch.tensor([[6, 9]])
    bonds = torch.zeros((1, 2, 2), dtype=torch.long)

    def positive_scores(atoms, bonds):
        return torch.ones((len(atoms), 1, 5))

    path = tmp_path / "trajectory.csv"
    result = evaluate_analytical(
        positive_scores,
        [(atoms, bonds, bonds)],
        DeviceManager({"accelerator": "cpu"}),
        max_steps=2,
        top_k=5,
        csv_path=path,
    )
    assert result["methods"]["learned"]["false_stops"] == 1
    assert result["methods"]["learned"]["applied_edits"] == 0
    assert result["methods"]["hybrid"]["mean_final_energy"] == 0
    assert "no_negative_score" in path.read_text()


def test_exact_difference_and_inverse():
    atoms = torch.tensor([[6, 9, 0]])
    bonds = torch.zeros((1, 3, 3), dtype=torch.long)
    i, j, states, _, _ = candidates(atoms, bonds)
    delta = exact_differences(atoms, bonds, i, j, states)
    edited = bonds.clone()
    edited[:, 0, 1] = edited[:, 1, 0] = 1
    assert delta[0, 0, 1] == analytical_energy(atoms, edited) - analytical_energy(atoms, bonds)
    inverse = exact_differences(atoms, edited, i, j, states)
    assert delta[0, 0, 1] == -inverse[0, 0, 0]
