"""Math attention with explicit first- and higher-order gradient support."""

import torch
from torch import nn

from graph_energy.models.structural_features import masked_statistics, pair_mask, symmetric


def mlp(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, output_dim)
    )


def condition(values, projection, graph):
    if projection is None:
        return values
    scale, offset = projection(graph).chunk(2, -1)
    shape = (values.shape[0],) + (1,) * (values.ndim - 2) + (values.shape[-1],)
    return values * (1 + scale.reshape(shape)) + offset.reshape(shape)


class JointGraphAttention(nn.Module):
    def __init__(self, h, e, g, heads, *, film, dynamic, edge_values, global_conditioning):
        super().__init__()
        self.heads, self.width = heads, h // heads
        self.film = film
        interaction_dim = h if film else heads
        self.qkv = nn.Linear(h, 3 * h)
        self.edge_add = nn.Linear(e, interaction_dim)
        self.edge_mul = nn.Linear(e, h) if film else None
        self.edge_value = nn.Linear(e, h, bias=False) if edge_values else None
        self.node_out = nn.Linear(h, h)
        self.edge_out = nn.Linear(interaction_dim, e) if dynamic else None
        self.node_condition = nn.Linear(g, 2 * h) if global_conditioning else None
        self.edge_condition = (
            nn.Linear(g, 2 * interaction_dim) if global_conditioning and dynamic else None
        )

    def forward(self, h, f, g, nodes):
        b, n, d = h.shape
        q, k, v = self.qkv(h).reshape(b, n, 3, self.heads, self.width).unbind(2)
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        scale = self.width**-0.5
        mask = nodes[:, None, None, :]
        messages = self.edge_value(f) if self.edge_value is not None else None
        if self.film:
            interaction = (q[:, :, :, None] * k[:, :, None, :]) * scale
            add = self.edge_add(f).reshape(b, n, n, self.heads, self.width)
            mul = self.edge_mul(f).reshape_as(add)
            interaction = interaction * (1 + mul.permute(0, 3, 1, 2, 4))
            interaction = interaction + add.permute(0, 3, 1, 2, 4)
            weights = interaction.masked_fill(~mask[..., None], -1e4).softmax(3)
            weights = weights.masked_fill(~mask[..., None], 0)
            update = (weights * v[:, :, None]).sum(3)
            if messages is not None:
                edge_values = messages.reshape_as(add).permute(0, 3, 1, 2, 4)
                update = update + (weights * edge_values).sum(3)
            edge_interaction = interaction.permute(0, 2, 3, 1, 4).reshape(b, n, n, d)
        else:
            interaction = (q @ k.transpose(-2, -1)) * scale + self.edge_add(f).permute(0, 3, 1, 2)
            weights = interaction.masked_fill(~mask, -1e4).softmax(-1).masked_fill(~mask, 0)
            update = weights @ v
            if messages is not None:
                edge_values = messages.reshape(b, n, n, self.heads, self.width)
                update = update + torch.einsum("bhij,bijhd->bhid", weights, edge_values)
            edge_interaction = interaction.permute(0, 2, 3, 1)
        update = self.node_out(
            condition(update.transpose(1, 2).reshape(b, n, d), self.node_condition, g)
        )
        edge_update = (
            self.edge_out(condition(edge_interaction, self.edge_condition, g))
            if self.edge_out is not None
            else None
        )
        return update, edge_update


class JointGraphTransformerBlock(nn.Module):
    def __init__(self, h, e, g, heads, dropout, *, global_state, **attention):
        super().__init__()
        self.attention = JointGraphAttention(h, e, g, heads, **attention)
        self.node_norm = nn.LayerNorm(h)
        self.edge_norm = nn.LayerNorm(e) if attention["dynamic"] else nn.Identity()
        self.node_ff = nn.Sequential(nn.LayerNorm(h), mlp(h, 2 * h, h))
        self.edge_ff = (
            nn.Sequential(nn.LayerNorm(e), mlp(e, 2 * e, e)) if attention["dynamic"] else None
        )
        self.global_norm = nn.LayerNorm(g) if global_state else nn.Identity()
        self.global_update = mlp(2 * (h + e) + g, 2 * g, g) if global_state else None
        self.global_ff = nn.Sequential(nn.LayerNorm(g), mlp(g, 2 * g, g)) if global_state else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, f, g, nodes):
        pairs = pair_mask(nodes)
        dh, df = self.attention(self.node_norm(h), self.edge_norm(f), self.global_norm(g), nodes)
        h = h + self.dropout(dh)
        h = (h + self.dropout(self.node_ff(h))).masked_fill(~nodes[..., None], 0)
        if df is not None:
            f = f + self.dropout(df)
            f = symmetric(f + self.dropout(self.edge_ff(f))).masked_fill(~pairs[..., None], 0)
        if self.global_update is not None:
            stats = torch.cat(
                (
                    self.global_norm(g),
                    masked_statistics(h, nodes),
                    masked_statistics(f, pairs.triu(1)),
                ),
                -1,
            )
            g = g + self.dropout(self.global_update(stats))
            g = g + self.dropout(self.global_ff(g))
        return h, f, g
