"""Controlled graph energy for neutral QM9 heavy-atom graphs."""

import torch


def analytical_energy(atoms, bonds):
    """Penalize excess valence and isolated heavy atoms.

    Missing valence can be filled by implicit hydrogen. Aromatic bonds count
    as 1.5. This heuristic is defined even for invalid corrupted graphs.
    """
    order = bonds.new_tensor([0.0, 1.0, 2.0, 3.0, 1.5], dtype=torch.float32)
    maximum = order.new_zeros(119)
    maximum[6:10] = order.new_tensor([4, 3, 2, 1])
    valence = order[bonds].sum(-1)
    excess = (valence - maximum[atoms]).clamp_min(0).square()
    return ((excess + (valence == 0)) * (atoms != 0)).sum(-1)


def exact_differences(atoms, bonds, i, j, states):
    """Evaluate every neighboring graph in a single batch."""
    pairs = len(i)
    count = len(states)
    neighbors = bonds[:, None].expand(-1, pairs * count, -1, -1).clone()
    action = torch.arange(pairs * count, device=bonds.device)
    left, right = i.repeat_interleave(count), j.repeat_interleave(count)
    replacement = states.repeat(pairs)
    neighbors[:, action, left, right] = replacement
    neighbors[:, action, right, left] = replacement
    energies = analytical_energy(atoms[:, None], neighbors)
    return (energies - analytical_energy(atoms, bonds)[:, None]).reshape(-1, pairs, count)
