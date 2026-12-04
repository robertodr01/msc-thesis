"""Dense graph encoder and Lightning objectives for edit scoring."""

import lightning.pytorch as pl
import torch
from torch import nn

from graph_energy.edits import candidates, reconstruction_deltas
from graph_energy.energy import exact_differences


class EditModel(pl.LightningModule):
    """Score every candidate with one encoding of the observed graph."""

    def __init__(self, direct=False, analytical=False):
        super().__init__()
        self.save_hyperparameters()
        self.atoms = nn.Embedding(119, 32, padding_idx=0)
        self.update = nn.Linear(64, 32)
        self.head = nn.Sequential(nn.Linear(74, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, atoms, current):
        i, j, states, old, _ = candidates(atoms, current)
        h = self.atoms(atoms)
        bonds = current.to(h.dtype)
        h = self.update(torch.cat((h, bonds @ h / bonds.sum(-1, keepdim=True).clamp_min(1)), -1))
        left, right = h[:, i], h[:, j]
        # Sum and product are invariant to swapping the endpoints.
        pair = torch.cat((left + right, left * right), -1)
        old_type = nn.functional.one_hot(old.squeeze(-1), 5).to(h.dtype)
        target = nn.functional.one_hot(states, 5).to(h.dtype)
        features = torch.cat(
            (
                torch.cat((pair, old_type), -1)[:, :, None].expand(-1, -1, 5, -1),
                target.expand(*pair.shape[:2], -1, -1),
            ),
            -1,
        )
        return self.head(features).squeeze(-1)

    def step(self, batch, stage):
        atoms, current, clean = batch
        i, j, states, old, mask = candidates(atoms, current)
        if self.hparams.analytical:
            delta = exact_differences(atoms, current, i, j, states)
        else:
            delta = reconstruction_deltas(clean, i, j, states, old)
        scores = self(atoms, current)
        # All objectives use lower scores for more beneficial edits.
        if self.hparams.direct:
            losses = nn.functional.binary_cross_entropy_with_logits(
                -scores, (delta < 0).float(), reduction="none"
            )
        else:
            losses = (scores - delta).square()
        loss = (losses * mask).sum() / mask.sum().clamp_min(1)
        self.log(f"{stage}_loss", loss, batch_size=len(atoms))
        return loss

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.step(batch, "validation")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=0.001)
