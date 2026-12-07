"""Differentiable structural statistics for padded undirected graphs."""

import torch
from torch import nn


def pair_mask(nodes):
    diagonal = torch.eye(nodes.shape[1], dtype=torch.bool, device=nodes.device)
    return (nodes[:, :, None] & nodes[:, None, :]) & ~diagonal


def symmetric(values):
    return (values + values.transpose(1, 2)) * 0.5


def masked_statistics(values, mask):
    """Mean and population variance, with zeros for empty sets."""
    axes = tuple(range(1, mask.ndim))
    mask = mask.unsqueeze(-1)
    count = mask.sum(axes, keepdim=True).clamp_min(1)
    mean = values.masked_fill(~mask, 0).sum(axes, keepdim=True) / count
    variance = (values - mean).square().masked_fill(~mask, 0).sum(axes, keepdim=True) / count
    return torch.cat((mean.flatten(1), variance.flatten(1)), dim=-1)


class StructuralFeatureEncoder(nn.Module):
    def forward(self, context, candidate, nodes):
        valid = pair_mask(nodes)
        adjacency = symmetric(torch.stack((context, candidate), -1)).masked_fill(
            ~valid[..., None], 0
        )
        c, a = adjacency.unbind(-1)
        c2, a2 = c @ c, a @ a
        tc = (c2 @ c).diagonal(dim1=-2, dim2=-1) / 2
        ta = (a2 @ a).diagonal(dim1=-2, dim2=-1) / 2
        node = torch.stack((c.sum(-1), a.sum(-1), tc, ta), -1)
        edge = torch.stack((c, a, c2, a2), -1).masked_fill(~valid[..., None], 0)
        graph = torch.stack(
            (
                nodes.sum(-1).to(a.dtype),
                c.sum((1, 2)) / 2,
                a.sum((1, 2)) / 2,
                tc.sum(-1) / 3,
                ta.sum(-1) / 3,
            ),
            -1,
        )
        return node, edge, graph
