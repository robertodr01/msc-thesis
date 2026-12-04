"""Typed bond candidates and reconstruction targets."""

import torch


def candidates(atoms, current):
    """Enumerate unordered pairs and mask padding and unchanged bond states."""
    i, j = torch.triu_indices(atoms.shape[-1], atoms.shape[-1], 1, device=atoms.device)
    states = torch.arange(5, device=atoms.device)
    old = current[:, i, j, None]
    mask = (atoms[:, i, None] != 0) & (atoms[:, j, None] != 0) & (old != states)
    return i, j, states, old, mask


def reconstruction_deltas(clean, i, j, states, old):
    """Return new minus old mismatch for each proposed bond replacement."""
    reference = clean[:, i, j, None]
    return (states != reference).float() - (old != reference).float()
