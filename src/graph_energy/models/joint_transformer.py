"""Joint structural node, edge and global representations for link prediction."""

import torch
from torch import nn

from graph_energy.models.joint_attention import JointGraphTransformerBlock, mlp
from graph_energy.models.structural_features import StructuralFeatureEncoder, pair_mask, symmetric


class JointGraphEncoder(nn.Module):
    def __init__(
        self,
        node_dim=4,
        hidden_dim=64,
        edge_hidden_dim=32,
        global_hidden_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        observable_edge_dim=0,
        *,
        structural_node_features=True,
        structural_edge_features=True,
        structural_global_features=True,
        dynamic_edges=True,
        film_attention=True,
        edge_aware_values=True,
        global_conditioning=True,
        global_state=True,
    ):
        super().__init__()
        if min(node_dim, hidden_dim, edge_hidden_dim, global_hidden_dim, num_layers, num_heads) < 1:
            raise ValueError("Feature dimensions, attention heads and layer count must be positive")
        if hidden_dim % num_heads or observable_edge_dim < 0:
            raise ValueError("Invalid attention dimensions or observable edge dimension")
        if not global_state and (global_conditioning or structural_global_features):
            raise ValueError(
                "Global conditioning and structural graph features require global state"
            )
        self.structural_features = StructuralFeatureEncoder()
        self.node_embedding = mlp(node_dim + 4 * structural_node_features, hidden_dim, hidden_dim)
        edge_input = 2 + 2 * structural_edge_features + observable_edge_dim
        self.edge_embedding = mlp(edge_input, edge_hidden_dim, edge_hidden_dim)
        self.global_embedding = (
            mlp(5, global_hidden_dim, global_hidden_dim) if structural_global_features else None
        )
        self.node_structure = structural_node_features
        self.edge_structure = structural_edge_features
        self.edge_dim = observable_edge_dim
        self.global_dim = global_hidden_dim
        self.layers = nn.ModuleList(
            JointGraphTransformerBlock(
                hidden_dim,
                edge_hidden_dim,
                global_hidden_dim,
                num_heads,
                dropout,
                film=film_attention,
                dynamic=dynamic_edges,
                edge_values=edge_aware_values,
                global_conditioning=global_conditioning,
                global_state=global_state,
            )
            for _ in range(num_layers)
        )

    def forward(self, x, context, candidate, nodes, observable_edges=None):
        sx, se, sg = self.structural_features(context, candidate, nodes)
        h = self.node_embedding(torch.cat((x, sx), -1) if self.node_structure else x)
        edges = se if self.edge_structure else se[..., :2]
        if observable_edges is not None:
            if observable_edges.shape != (*context.shape, self.edge_dim):
                raise ValueError("Unexpected observable edge feature shape")
            edges = torch.cat((edges, symmetric(observable_edges)), -1)
        elif self.edge_dim:
            raise ValueError("Observable edge features are required by the encoder")
        mask = pair_mask(nodes)
        h = h.masked_fill(~nodes[..., None], 0)
        f = self.edge_embedding(edges.masked_fill(~mask[..., None], 0))
        f = f.masked_fill(~mask[..., None], 0)
        g = (
            self.global_embedding(sg)
            if self.global_embedding
            else x.new_zeros((len(x), self.global_dim))
        )
        for layer in self.layers:
            h, f, g = layer(h, f, g, nodes)
        return h, f, g


def pair_features(h, f, context, candidate):
    i, j = h[:, :, None], h[:, None, :]
    raw = symmetric(torch.stack((context, candidate), -1))
    return torch.cat((i + j, i * j, f, raw), -1)


class JointGraphEnergyTransformer(nn.Module):
    def __init__(
        self,
        hidden_dim=64,
        edge_hidden_dim=32,
        global_hidden_dim=32,
        *,
        global_energy=True,
        **kwargs,
    ):
        super().__init__()
        if global_energy and not kwargs.get("global_state", True):
            raise ValueError("The global energy contribution requires global state")
        self.encoder = JointGraphEncoder(
            hidden_dim=hidden_dim,
            edge_hidden_dim=edge_hidden_dim,
            global_hidden_dim=global_hidden_dim,
            **kwargs,
        )
        self.pair_head = mlp(2 * hidden_dim + edge_hidden_dim + 2, hidden_dim, 1)
        self.global_head = mlp(global_hidden_dim, global_hidden_dim, 1) if global_energy else None

    def forward(self, x, context, candidate, nodes, observable_edges=None):
        h, f, g = self.encoder(x, context, candidate, nodes, observable_edges)
        contributions = self.pair_head(pair_features(h, f, context, candidate)).squeeze(-1)
        energy = contributions.masked_fill(~pair_mask(nodes).triu(1), 0).sum((1, 2))
        return energy if self.global_head is None else energy + self.global_head(g).squeeze(-1)


class JointDirectGraphTransformer(nn.Module):
    def __init__(self, hidden_dim=64, edge_hidden_dim=32, **kwargs):
        super().__init__()
        self.encoder = JointGraphEncoder(
            hidden_dim=hidden_dim, edge_hidden_dim=edge_hidden_dim, **kwargs
        )
        self.head = mlp(2 * hidden_dim + edge_hidden_dim + 2, hidden_dim, 1)

    def forward(self, x, context, nodes, observable_edges=None):
        h, f, _ = self.encoder(x, context, context, nodes, observable_edges)
        return self.head(pair_features(h, f, context, context)).squeeze(-1)
