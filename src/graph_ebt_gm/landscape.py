"""Controlled sections through the learned scalar potential."""

from functools import partial

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from graph_ebt_gm.evaluation import write_csv


def field_section(model, decoder, x, c, n, z0, direction, orth, a, b):
    steps = len(a)
    z = (z0 + a[:, None] * direction + b[:, None] * orth).requires_grad_(True)
    energy = model(
        x.expand(steps, -1, -1),
        c.expand(steps, -1, -1),
        decoder.adjacency(z),
        n.expand(steps, -1),
    )
    grad = torch.autograd.grad(energy.sum(), z)[0]
    return energy.detach(), grad.detach(), z.detach()


def run_landscape(module, manager, output, indices=(0, 1, 2)):
    """Read paired inputs already saved by evaluate, after ordinary inference."""
    if module.kind != "ebt":
        raise ValueError("Landscape needs an energy model")
    module = manager.move(module).eval().requires_grad_(False)
    with np.load(output / "trajectories.npz") as inputs:
        records = []
        planes = {}
        for index in indices:
            if index >= len(inputs["x"]):
                continue
            x, c, n, z0, labels, mask = manager.move(
                tuple(
                    torch.from_numpy(inputs[key][index : index + 1])
                    for key in ("x", "context", "nodes", "initial", "labels", "mask")
                )
            )
            if int(mask.sum()) < 2:
                continue
            observed = (
                manager.move(torch.from_numpy(inputs["observed"][index : index + 1]))
                if ("observed" in inputs)
                else None
            )
            decoder = module.decoder(c, n, observed)
            model = module.energy(observed)
            target = module.matching.target_logit_magnitude * (2 * labels - 1)
            direction = (target - z0).masked_fill(~mask, 0)
            norm = direction.norm()
            if norm.item() == 0:
                continue
            unit = direction / norm
            noise = torch.randn(
                z0.shape, dtype=z0.dtype, generator=torch.Generator().manual_seed(index + 2026)
            ).to(z0.device)
            noise = noise.masked_fill(~mask, 0)
            orth = noise - (noise * unit).sum() * unit
            if orth.norm().item() < 1e-8:
                continue
            orth = orth / orth.norm() * norm

            field = partial(field_section, model, decoder, x, c, n, z0, direction, orth)
            times = torch.linspace(-0.25, 1.5, 36, device=z0.device)
            center, _, _ = field(times.new_zeros(1), times.new_zeros(1))
            eps = 1e-3
            a = torch.cat((times, times + eps, times - eps))
            e, g, logits = field(a, torch.zeros_like(a))
            count = len(times)
            numeric = (e[count : 2 * count] - e[2 * count :]) / (2 * eps)
            y = labels[mask].cpu().numpy()
            for step in range(count):
                scores = logits[step : step + 1][mask]
                denom = g[step].norm() * norm
                records.append(
                    {
                        "graph": index,
                        "t": times[step].item(),
                        "energy_change": (e[step] - center[0]).item(),
                        "bce": F.binary_cross_entropy_with_logits(scores, labels[mask]).item(),
                        "ap": float(average_precision_score(y, scores.cpu().numpy()))
                        if y.any()
                        else None,
                        "directional_derivative": (g[step] * direction[0]).sum().item(),
                        "finite_difference": numeric[step].item(),
                        "cosine_descent_target": (-(g[step] * direction[0]).sum() / denom).item()
                        if denom.item()
                        else None,
                    }
                )
            axis_a = torch.linspace(-0.25, 1.5, 21, device=z0.device)
            axis_b = torch.linspace(-0.75, 0.75, 21, device=z0.device)
            grid_b, grid_a = torch.meshgrid(axis_b, axis_a, indexing="ij")
            energy_grid, velocity_x, velocity_y = [], [], []
            for av, bv in zip(grid_a.flatten().split(32), grid_b.flatten().split(32), strict=True):
                values, gradients, _ = field(av, bv)
                energy_grid.extend((values - center[0]).cpu().tolist())
                velocity_x.extend((-(gradients * direction).sum(1) / norm.square()).cpu().tolist())
                velocity_y.extend((-(gradients * orth).sum(1) / norm.square()).cpu().tolist())
            keys = sorted(
                (key for key in inputs if key.startswith("logits_")),
                key=lambda key: int(key.split("_")[1]),
            )
            states = np.stack([inputs[key][index] - z0[0].cpu().numpy() for key in keys])
            planes[f"graph_{index}"] = np.stack(
                (
                    np.array(energy_grid).reshape(21, 21),
                    np.array(velocity_x).reshape(21, 21),
                    np.array(velocity_y).reshape(21, 21),
                )
            )
            planes[f"path_{index}"] = np.stack(
                (
                    states @ direction[0].cpu().numpy() / norm.square().item(),
                    states @ orth[0].cpu().numpy() / norm.square().item(),
                )
            )
            planes["a"], planes["b"] = axis_a.cpu().numpy(), axis_b.cpu().numpy()
        if records:
            write_csv(output / "landscape_1d.csv", records)
            np.savez_compressed(output / "landscape_2d.npz", **planes)
