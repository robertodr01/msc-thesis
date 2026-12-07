"""Bond channels for the existing reference Transformer and its readouts."""

import torch
from torch import nn

from graph_energy.models.reference_transformer import JointGraphEncoder, readout_features
from graph_energy.models.selection import EXTENSIONS
from graph_energy.models.structural_features import pair_mask


class BondCompletion(nn.Module):
    def __init__(self, config, classes, categorical, direct):
        super().__init__()
        options = dict(config)
        family = options.pop("encoder", None)
        if family not in ("joint_core", "joint_extended"):
            raise ValueError("Bond completion requires the reference joint encoder")
        if family == "joint_extended":
            defaults = {
                k: v for k, v in EXTENSIONS.items() if not (direct and k == "global_energy")
            }
            options = defaults | options
        if options.pop("global_energy", False):
            raise ValueError("Bond completion uses the binary reference's pair-only energy")
        if options.pop("edge_dim", 2) != 2:
            raise ValueError("Bond channels define edge_dim for this task")
        self.classes, self.categorical, self.direct = classes, categorical, direct
        hidden = options.get("hidden_dim", 64)
        edge = options.get("edge_hidden_dim", 32)
        extra = classes - 1 + classes * categorical
        self.encoder = JointGraphEncoder(edge_dim=2 + extra, **options)
        readout_dim = 2 * hidden + edge + 2 + (extra if categorical else 0)
        self.head = nn.Sequential(
            nn.Linear(readout_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, classes if direct and categorical else 1, bias=direct),
        )

    def forward(self, x, context, candidate, nodes, observed):
        valid = pair_mask(nodes)
        observed_types = torch.nn.functional.one_hot(observed, self.classes)[..., 1:].to(x.dtype)
        observed_types = observed_types * context[..., None]
        if self.categorical:
            probabilities = candidate
            candidate = (1 - probabilities[..., 0]).masked_fill(~valid, 0)
            extra = torch.cat((observed_types, probabilities), -1)
        else:
            extra = observed_types
        h, f, _ = self.encoder(x, context, candidate, nodes, extra)
        raw = readout_features(h, f, context, candidate)
        pairs = self.head(torch.cat((raw, extra), -1) if self.categorical else raw)
        if self.direct:
            return pairs if self.categorical else pairs.squeeze(-1)
        return pairs.squeeze(-1).masked_fill(~valid.triu(1), 0).sum((1, 2))

    def direct_logits(self, x, context, nodes, observed):
        candidate = context
        if self.categorical:
            candidate = torch.nn.functional.one_hot(observed, self.classes).to(x.dtype)
            candidate = candidate * pair_mask(nodes)[..., None]
        return self(x, context, candidate, nodes, observed)
