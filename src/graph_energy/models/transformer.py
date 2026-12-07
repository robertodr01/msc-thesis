"""Dense edge-biased attention with explicit differentiable math."""

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, dim, heads, dropout, edge_aware_values=False):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.bias = nn.Linear(2, heads, bias=False)
        self.out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)
        self.edge_value = nn.Linear(2, dim, bias=False) if edge_aware_values else None

    def forward(self, h, edges, nodes):
        b, n, d = h.shape
        qkv = self.qkv(self.norm1(h)).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        logits = q @ k.transpose(-2, -1) / (d // self.heads) ** 0.5
        logits = logits + self.bias(edges).permute(0, 3, 1, 2)
        attention = logits.masked_fill(~nodes[:, None, None, :], -1e4).softmax(-1)
        update = attention @ v
        if self.edge_value is not None:
            values = self.edge_value(edges).reshape(b, n, n, self.heads, d // self.heads)
            update = update + torch.einsum("bhij,bijhd->bhid", attention, values)
        update = update.transpose(1, 2).reshape(b, n, d)
        h = h + self.dropout(self.out(update))
        return (h + self.dropout(self.ff(self.norm2(h)))) * nodes[..., None]


class Encoder(nn.Module):
    def __init__(
        self, hidden_dim=64, num_layers=2, num_heads=4, dropout=0.0, edge_aware_values=False
    ):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.embed = nn.Linear(4, hidden_dim)
        self.layers = nn.ModuleList(
            Block(hidden_dim, num_heads, dropout, edge_aware_values) for _ in range(num_layers)
        )

    def forward(self, x, context, candidate, nodes):
        valid = nodes[:, :, None] & nodes[:, None, :]
        edges = torch.stack((context, candidate), -1) * valid[..., None]
        h = self.embed(x) * nodes[..., None]
        for layer in self.layers:
            h = layer(h, edges, nodes)
        return h, edges


class GraphEnergyTransformer(nn.Module):
    def __init__(self, hidden_dim=64, **kwargs):
        super().__init__()
        self.encoder = Encoder(hidden_dim, **kwargs)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, x, context, candidate, node_mask):
        h, edges = self.encoder(x, context, candidate, node_mask)
        i, j = h[:, :, None], h[:, None, :]
        # A nonlinear pair readout lets the energy respond differently to equal
        # bond changes between different chemical environments.
        pair_energy = self.head(torch.cat((i + j, i * j, edges), -1)).squeeze(-1)
        valid = (node_mask[:, :, None] & node_mask[:, None, :]).triu(diagonal=1)
        return (pair_energy * valid).sum((1, 2))


class DirectGraphTransformer(nn.Module):
    def __init__(self, hidden_dim=64, **kwargs):
        super().__init__()
        self.encoder = Encoder(hidden_dim, **kwargs)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, context, nodes):
        h, _ = self.encoder(x, context, context, nodes)
        i, j = h[:, :, None], h[:, None, :]
        return self.head(torch.cat((i + j, i * j), -1)).squeeze(-1)
