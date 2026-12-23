"""Joint node and edge representations for molecular candidate energies."""

import torch
from graph_ebt_rwpe.models.transformer import Encoder
from torch import nn
from torch.nn import functional as F


def valid_pairs(nodes):
    diagonal = torch.eye(nodes.shape[1], dtype=torch.bool, device=nodes.device)
    return nodes[:, :, None] & nodes[:, None, :] & ~diagonal


def observed_features(x, context, nodes, names):
    adjacency = (context > 0).to(x.dtype)
    values = {}
    if "common_neighbors" in names:
        values["common_neighbors"] = (adjacency @ adjacency)[..., None]
    if "degree" in names:
        degree = adjacency.sum(-1)
        values["degree"] = (degree[:, :, None] + degree[:, None, :])[..., None]
    if "atom_pair" in names:
        left, right = x[:, :, None], x[:, None, :]
        values["atom_pair"] = torch.cat((left + right, left * right), -1)
    if {"distance", "component"}.intersection(names):
        n = context.shape[-1]
        diagonal = torch.eye(n, dtype=torch.bool, device=x.device)
        distance = torch.where(diagonal, 0, torch.where(context > 0, 1, n))
        for k in range(n):
            distance = torch.minimum(distance, distance[:, :, k, None] + distance[:, None, k, :])
        size = nodes.sum(-1).clamp_min(1)[:, None, None]
        values["distance"] = (torch.minimum(distance, size).to(x.dtype) / size)[..., None]
        values["component"] = (distance < n).to(x.dtype)[..., None]
    return [values[name] for name in names]


class JointBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.node_norm = nn.LayerNorm(width)
        self.edge_norm = nn.LayerNorm(width)
        self.condition = nn.Linear(width, 2 * heads)
        self.nodes_out = nn.Linear(width, width)
        self.edges_out = nn.Linear(heads + 3 * width, width)
        self.node_ff = self.feedforward(width)
        self.edge_ff = self.feedforward(width)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def feedforward(width):
        return nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width)
        )

    def forward(self, nodes, edges, node_mask, pair_mask):
        b, n, width = nodes.shape
        h = self.node_norm(nodes)
        e = self.edge_norm(edges)
        q, k, v = self.qkv(h).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)).permute(0, 2, 3, 1) / (width // self.heads) ** 0.5
        mul, add = self.condition(e).chunk(2, -1)
        scores = scores * (1 + mul) + add
        attention = (
            scores.permute(0, 3, 1, 2).masked_fill(~node_mask[:, None, None, :], -1e4).softmax(-1)
        )
        update = (attention @ v).transpose(1, 2).reshape(b, n, width)
        left, right = h[:, :, None], h[:, None, :]
        symmetric_scores = (scores + scores.transpose(1, 2)) * 0.5
        edge_update = self.edges_out(
            torch.cat((symmetric_scores, left + right, left * right, e), -1)
        )
        nodes = nodes + self.dropout(self.nodes_out(update))
        edges = edges + self.dropout(edge_update)
        nodes = (nodes + self.dropout(self.node_ff(nodes))) * node_mask[..., None]
        edges = edges + self.dropout(self.edge_ff(edges))
        edges = (edges + edges.transpose(1, 2)) * 0.5 * pair_mask[..., None]
        return nodes, edges


class EdgeEnergy(nn.Module):
    def __init__(
        self,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        rwpe=None,
        aggregation="all",
        features=(),
    ):
        super().__init__()
        dimensions = dict(distance=1, component=1, common_neighbors=1, degree=1, atom_pair=8)
        if aggregation not in {"all", "unknown"} or len(set(features)) != len(features):
            raise ValueError("Invalid pair aggregation or duplicate structural features")
        self.encoder = Encoder(hidden_dim, 0, num_heads, dropout, rwpe=rwpe, edge_dim=9)
        self.aggregation = aggregation
        self.features = features
        self.candidate_projection = nn.Linear(5, hidden_dim, bias=False)
        self.edge_projection = nn.Linear(
            hidden_dim + 5 + sum(dimensions[k] for k in features), hidden_dim
        )
        self.layers = nn.ModuleList(
            JointBlock(hidden_dim, num_heads, dropout) for _ in range(num_layers)
        )
        self.head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1, bias=False)
        )

    def encode(self, x, context, candidate, nodes, *, detach_candidate=None):
        mask = valid_pairs(nodes)
        h, _ = self.encoder(x, context, candidate, nodes, detach_candidate=detach_candidate)
        observed = F.one_hot(context, 5)[..., 1:].to(candidate)
        edge_input = torch.cat(
            (
                observed,
                (context > 0)[..., None].to(candidate),
                self.candidate_projection(candidate),
                *observed_features(x, context, nodes, self.features),
            ),
            -1,
        )
        edges = self.edge_projection(edge_input) * mask[..., None]
        for layer in self.layers:
            h, edges = layer(h, edges, nodes, mask)
        return h, edges

    def energy_terms(self, x, context, candidate, nodes, *, detach_candidate=None):
        h, edges = self.encode(x, context, candidate, nodes, detach_candidate=detach_candidate)
        left, right = h[:, :, None], h[:, None, :]
        pair = self.head(torch.cat((left + right, left * right, edges), -1)).squeeze(-1)
        valid = valid_pairs(nodes)
        pair = pair * valid
        if self.aggregation == "unknown":
            valid = valid & (context == 0)
        return (pair * valid.triu(1)).sum((1, 2)), pair

    def forward(self, x, context, candidate, nodes, *, detach_candidate=None):
        return self.energy_terms(x, context, candidate, nodes, detach_candidate=detach_candidate)[0]
