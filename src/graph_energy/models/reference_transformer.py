"""Joint Transformer adapted from Vignac et al., ICLR 2023.

Reference: cvignac/DiGress at bdfa10cdedc9e274c755ac17dc42d633ea8f5909.
The upstream copyright and MIT terms are in licenses/graph-transformer-reference.txt.
"""

import torch
from torch import nn

from graph_energy.models.structural_features import StructuralFeatureEncoder, pair_mask, symmetric


def activation(name):
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unknown activation: {name}")


def reference_statistics(values, mask):
    """Masked mean, extrema and sample standard deviation."""
    values = values.flatten(1, -2)
    mask = mask.flatten(1)[..., None]
    count = mask.sum(1)
    mean = values.masked_fill(~mask, 0).sum(1) / count.clamp_min(1)
    low = values.masked_fill(~mask, torch.inf).amin(1).masked_fill(count == 0, 0)
    high = values.masked_fill(~mask, -torch.inf).amax(1).masked_fill(count == 0, 0)
    variance = (values - mean[:, None]).square().masked_fill(~mask, 0).sum(1)
    variance = variance / (count - 1).clamp_min(1)
    # Avoid singular first/second derivatives of sqrt(0), including identical values.
    positive = (variance > 1e-12) & (count > 1)
    std = torch.where(positive, variance, 1).sqrt().masked_fill(~positive, 0)
    return torch.cat((mean, low, high, std), -1)


def smooth_statistics(values, mask):
    values = values.flatten(1, -2)
    mask = mask.flatten(1)[..., None]
    count = mask.sum(1).clamp_min(1)
    mean = values.masked_fill(~mask, 0).sum(1) / count
    variance = (values - mean[:, None]).square().masked_fill(~mask, 0).sum(1) / count
    return torch.cat((mean, variance), -1)


class JointGraphAttention(nn.Module):
    def __init__(
        self,
        h,
        e,
        g,
        heads,
        *,
        activation_name="relu",
        global_pooling="reference_statistics",
        edge_aware_values=False,
    ):
        super().__init__()
        self.heads, self.width = heads, h // heads
        if global_pooling == "reference_statistics":
            self.pool, count = reference_statistics, 4
        elif global_pooling == "mean_variance":
            self.pool, count = smooth_statistics, 2
        else:
            raise ValueError(f"Unknown global pooling: {global_pooling}")
        self.q, self.k, self.v = (nn.Linear(h, h) for _ in range(3))
        self.e_add, self.e_mul = nn.Linear(e, h), nn.Linear(e, h)
        self.y_e_add, self.y_e_mul = nn.Linear(g, h), nn.Linear(g, h)
        self.y_x_add, self.y_x_mul = nn.Linear(g, h), nn.Linear(g, h)
        self.y_y = nn.Linear(g, g)
        self.x_y, self.e_y = nn.Linear(count * h, g), nn.Linear(count * e, g)
        self.x_out, self.e_out = nn.Linear(h, h), nn.Linear(h, e)
        self.y_out = nn.Sequential(nn.Linear(g, g), activation(activation_name), nn.Linear(g, g))
        self.edge_value = nn.Linear(e, h, bias=False) if edge_aware_values else None

    def forward(self, h, f, g, nodes):
        batch, size, _ = h.shape
        valid = nodes[:, :, None] & nodes[:, None, :]
        q, k, v = (
            projection(h)
            .masked_fill(~nodes[..., None], 0)
            .reshape(batch, size, self.heads, self.width)
            for projection in (self.q, self.k, self.v)
        )
        scores = q[:, :, None] * k[:, None, :] * self.width**-0.5
        add = self.e_add(f).masked_fill(~valid[..., None], 0).reshape_as(scores)
        mul = self.e_mul(f).masked_fill(~valid[..., None], 0).reshape_as(scores)
        scores = scores * (1 + mul) + add
        edge_update = self.y_e_add(g)[:, None, None] + (
            1 + self.y_e_mul(g)[:, None, None]
        ) * scores.flatten(3)
        edge_update = self.e_out(edge_update).masked_fill(~valid[..., None], 0)
        destinations = nodes[:, None, :, None, None]
        # A finite filler for an empty graph prevents NaNs inside softmax.
        keys = destinations | ~nodes.any(1)[:, None, None, None, None]
        attention = scores.masked_fill(~keys, -torch.inf).softmax(2)
        attention = attention.masked_fill(~destinations, 0)
        update = (attention * v[:, None]).sum(2)
        if self.edge_value is not None:
            update = update + (attention * self.edge_value(f).reshape_as(scores)).sum(2)
        node_update = self.y_x_add(g)[:, None] + (1 + self.y_x_mul(g)[:, None]) * update.flatten(2)
        node_update = self.x_out(node_update).masked_fill(~nodes[..., None], 0)
        graph_update = self.y_out(
            self.y_y(g) + self.x_y(self.pool(h, nodes)) + self.e_y(self.pool(f, valid))
        )
        return node_update, edge_update, graph_update


class JointGraphTransformerBlock(nn.Module):
    def __init__(self, h, e, g, heads, widths, dropout, activation_name, **attention):
        super().__init__()
        self.attention = JointGraphAttention(
            h, e, g, heads, activation_name=activation_name, **attention
        )
        dims = (h, e, g)
        self.attention_norm = nn.ModuleList(nn.LayerNorm(dim) for dim in dims)
        self.ff_norm = nn.ModuleList(nn.LayerNorm(dim) for dim in dims)
        self.ff = nn.ModuleList(
            nn.Sequential(
                nn.Linear(dim, width),
                activation(activation_name),
                nn.Dropout(dropout),
                nn.Linear(width, dim),
                nn.Dropout(dropout),
            )
            for dim, width in zip(dims, widths, strict=True)
        )
        self.attention_dropout = nn.Dropout(dropout)

    def forward(self, h, f, g, nodes):
        updates = self.attention(h, f, g, nodes)
        values = (h, f, g)
        combined = [
            norm(value + self.attention_dropout(delta))
            for norm, value, delta in zip(self.attention_norm, values, updates, strict=True)
        ]
        return tuple(
            norm(value + ff(value))
            for norm, value, ff in zip(self.ff_norm, combined, self.ff, strict=True)
        )


def embedding(inputs, hidden, activation_name):
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        activation(activation_name),
        nn.Linear(hidden, hidden),
        activation(activation_name),
    )


class JointGraphEncoder(nn.Module):
    def __init__(
        self,
        node_dim=4,
        edge_dim=2,
        global_input_dim=1,
        hidden_dim=64,
        edge_hidden_dim=32,
        global_hidden_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        activation="relu",
        global_pooling="reference_statistics",
        edge_aware_values=False,
        structural_features=False,
        symmetrize_intermediate_edges=False,
        node_ff_dim=None,
        edge_ff_dim=None,
        global_ff_dim=None,
    ):
        super().__init__()
        dims = (hidden_dim, edge_hidden_dim, global_hidden_dim)
        if min(*dims, node_dim, num_heads, num_layers) < 1 or hidden_dim % num_heads:
            raise ValueError("Invalid graph Transformer dimensions")
        if edge_dim < 2 or global_input_dim < 1:
            raise ValueError("Input must include two adjacency channels and the node count")
        self.extra_edge_dim = edge_dim - 2
        self.extra_global_dim = global_input_dim - 1
        self.symmetrize_intermediate_edges = symmetrize_intermediate_edges
        self.structural = StructuralFeatureEncoder() if structural_features else None
        self.node_embedding = embedding(node_dim + 4 * structural_features, hidden_dim, activation)
        self.edge_embedding = embedding(
            edge_dim + 2 * structural_features, edge_hidden_dim, activation
        )
        self.global_embedding = embedding(
            global_input_dim + 4 * structural_features, global_hidden_dim, activation
        )
        widths = (
            node_ff_dim or 2 * hidden_dim,
            edge_ff_dim or 2 * edge_hidden_dim,
            global_ff_dim or 2 * global_hidden_dim,
        )
        self.layers = nn.ModuleList(
            JointGraphTransformerBlock(
                *dims,
                num_heads,
                widths,
                dropout,
                activation,
                global_pooling=global_pooling,
                edge_aware_values=edge_aware_values,
            )
            for _ in range(num_layers)
        )

    def forward(self, x, context, candidate, nodes, observable_edges=None, observable_globals=None):
        edges = torch.stack((context, candidate), -1)
        graph = nodes.sum(-1, keepdim=True).to(x.dtype)
        if self.structural is not None:
            sx, se, sg = self.structural(context, candidate, nodes)
            x, edges, graph = torch.cat((x, sx), -1), torch.cat((edges, se[..., 2:]), -1), sg
        if self.extra_edge_dim:
            if observable_edges is None or observable_edges.shape != (
                *context.shape,
                self.extra_edge_dim,
            ):
                raise ValueError("Observable edge input dimensions do not match")
            edges = torch.cat((edges, observable_edges), -1)
        elif observable_edges is not None:
            raise ValueError("No additional edge channels configured")
        if self.extra_global_dim:
            if observable_globals is None or observable_globals.shape != (
                len(x),
                self.extra_global_dim,
            ):
                raise ValueError("Observable global input dimensions do not match")
            graph = torch.cat((graph, observable_globals), -1)
        elif observable_globals is not None:
            raise ValueError("No additional global channels configured")
        valid = nodes[:, :, None] & nodes[:, None, :]
        h = self.node_embedding(x).masked_fill(~nodes[..., None], 0)
        f = symmetric(self.edge_embedding(edges)).masked_fill(~valid[..., None], 0)
        g = self.global_embedding(graph)
        for layer in self.layers:
            h, f, g = layer(h, f, g, nodes)
            if self.symmetrize_intermediate_edges:
                f = symmetric(f)
        h = h.masked_fill(~nodes[..., None], 0)
        f = symmetric(f).masked_fill(~pair_mask(nodes)[..., None], 0)
        return h, f, g


def readout_features(h, f, context, candidate):
    left, right = h[:, :, None], h[:, None, :]
    raw = symmetric(torch.stack((context, candidate), -1))
    return torch.cat((left + right, left * right, f, raw), -1)


class JointGraphEnergyTransformer(nn.Module):
    """E1 symmetric pair readout over the reference encoder's final latents."""

    def __init__(
        self,
        hidden_dim=64,
        edge_hidden_dim=32,
        global_hidden_dim=32,
        global_energy=False,
        **encoder,
    ):
        super().__init__()
        self.encoder = JointGraphEncoder(
            hidden_dim=hidden_dim,
            edge_hidden_dim=edge_hidden_dim,
            global_hidden_dim=global_hidden_dim,
            **encoder,
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_hidden_dim + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        self.global_head = (
            nn.Sequential(
                nn.Linear(global_hidden_dim, global_hidden_dim),
                nn.SiLU(),
                nn.Linear(global_hidden_dim, 1),
            )
            if global_energy
            else None
        )

    def forward(self, x, context, candidate, nodes, observable_edges=None, observable_globals=None):
        h, f, g = self.encoder(x, context, candidate, nodes, observable_edges, observable_globals)
        pair = self.head(readout_features(h, f, context, candidate)).squeeze(-1)
        energy = pair.masked_fill(~pair_mask(nodes).triu(1), 0).sum((1, 2))
        return energy if self.global_head is None else energy + self.global_head(g).squeeze(-1)


class JointDirectGraphTransformer(nn.Module):
    """Predict editable pair logits from context alone."""

    def __init__(self, hidden_dim=64, edge_hidden_dim=32, **encoder):
        super().__init__()
        self.encoder = JointGraphEncoder(
            hidden_dim=hidden_dim, edge_hidden_dim=edge_hidden_dim, **encoder
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_hidden_dim + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, context, nodes, observable_edges=None, observable_globals=None):
        h, f, _ = self.encoder(x, context, context, nodes, observable_edges, observable_globals)
        return self.head(readout_features(h, f, context, context)).squeeze(-1)
