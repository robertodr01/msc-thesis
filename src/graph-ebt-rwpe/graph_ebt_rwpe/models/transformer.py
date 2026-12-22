"""Dense edge-biased attention with explicit differentiable math."""

import torch
from torch import nn

from graph_ebt_rwpe.models.rwpe import random_walk_pe


class Block(nn.Module):
    def __init__(self, dim, heads, dropout, edge_dim=2):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.bias = nn.Linear(edge_dim, heads, bias=False)
        self.out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edges, nodes):
        b, n, d = h.shape
        qkv = self.qkv(self.norm1(h)).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        logits = q @ k.transpose(-2, -1) / (d // self.heads) ** 0.5
        logits = logits + self.bias(edges).permute(0, 3, 1, 2)
        attention = logits.masked_fill(~nodes[:, None, None, :], -1e4).softmax(-1)
        update = (attention @ v).transpose(1, 2).reshape(b, n, d)
        h = h + self.dropout(self.out(update))
        return (h + self.dropout(self.ff(self.norm2(h)))) * nodes[..., None]


class Encoder(nn.Module):
    def __init__(
        self, hidden_dim=64, num_layers=2, num_heads=4, dropout=0.0, *, rwpe=None, edge_dim=2
    ):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.embed = nn.Linear(4, hidden_dim)
        self.layers = nn.ModuleList(
            Block(hidden_dim, num_heads, dropout, edge_dim) for _ in range(num_layers)
        )

        settings = rwpe or {}
        self.mode = settings.get("mode", "none")
        self.walk_length = settings.get("walk_length", 8)
        self.detach = settings.get("detach", False)
        if self.mode not in {"none", "context", "candidate", "hybrid", "matched"}:
            raise ValueError(f"Unknown RWPE mode: {self.mode}")
        if self.walk_length < 1 or (self.detach and self.mode not in {"candidate", "hybrid"}):
            raise ValueError("Invalid walk length or candidate stop-gradient setting")

        def projection(input_dim, width):
            return nn.Sequential(
                nn.Linear(input_dim, width), nn.SiLU(), nn.Linear(width, hidden_dim)
            )

        # Extra parameters must not shift initialization of the shared energy head.
        with torch.random.fork_rng(devices=[]):
            if self.mode in {"context", "hybrid"}:
                self.rwpe_context = projection(self.walk_length, hidden_dim)
            if self.mode in {"candidate", "hybrid"}:
                self.rwpe_candidate = projection(self.walk_length, hidden_dim)
            if self.mode == "matched":
                width = round(hidden_dim * (self.walk_length + hidden_dim + 1) / (hidden_dim + 5))
                self.atomic_projection = projection(4, width)

    def forward(self, x, context, candidate, nodes, *, detach_candidate=None):
        valid = nodes[:, :, None] & nodes[:, None, :]
        if candidate.ndim == 4:
            # Context channels mark observed types. Candidate channels include no bond.
            observed = torch.nn.functional.one_hot(context, candidate.shape[-1])[..., 1:]
            edges = torch.cat((observed, candidate), dim=-1)
            context = observed.sum(-1).to(candidate.dtype)
            candidate = candidate[..., 1:].sum(-1)
        else:
            edges = torch.stack((context, candidate), -1)
        edges = edges * valid[..., None]
        h = self.embed(x)
        if self.mode in {"context", "hybrid"}:
            h = h + self.rwpe_context(random_walk_pe(context, nodes, self.walk_length))
        if self.mode in {"candidate", "hybrid"}:
            stop_gradient = self.detach if detach_candidate is None else detach_candidate
            pe = random_walk_pe(candidate, nodes, self.walk_length)
            if stop_gradient:
                pe = pe.detach()
            h = h + self.rwpe_candidate(pe)
        if self.mode == "matched":
            h = h + self.atomic_projection(x)
        h = h * nodes[..., None]
        for layer in self.layers:
            h = layer(h, edges, nodes)
        return h, edges


class GraphEnergyTransformer(nn.Module):
    def __init__(self, hidden_dim=64, *, edge_dim=2, **kwargs):
        super().__init__()
        self.encoder = Encoder(hidden_dim, edge_dim=edge_dim, **kwargs)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, x, context, candidate, node_mask, *, detach_candidate=None):
        h, edges = self.encoder(x, context, candidate, node_mask, detach_candidate=detach_candidate)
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


class TypedDirectGraphTransformer(nn.Module):
    """Predict five bond classes using typed observed edges and context RWPE."""

    def __init__(self, hidden_dim=64, **kwargs):
        super().__init__()
        from graph_ebt_rwpe.data import BOND_CLASSES

        edge_dim = 2 * BOND_CLASSES - 1
        self.encoder = Encoder(hidden_dim, edge_dim=edge_dim, **kwargs)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, BOND_CLASSES),
        )

    def forward(self, x, context, nodes):
        observed = torch.nn.functional.one_hot(context, self.head[-1].out_features).to(x.dtype)
        h, edges = self.encoder(x, context, observed, nodes)
        i, j = h[:, :, None], h[:, None, :]
        return self.head(torch.cat((i + j, i * j, edges), dim=-1))
