"""Paired validation trajectories and within-graph energy diagnostics."""

import csv
import hashlib
import json
from collections import defaultdict
from functools import partial
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from graph_ebt_gm.losses import masked_mse
from graph_energy.metrics import link_metrics
from graph_energy.refinement import refine


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cosine(a, b, mask):
    a, b = a.masked_fill(~mask, 0), b.masked_fill(~mask, 0)
    denominator = a.norm(dim=1) * b.norm(dim=1)
    return torch.where(denominator > 0, (a * b).sum(1) / denominator.clamp_min(1e-12), torch.nan)


def initialize(decoder, std, rng, strategy, perturb_std):
    z = decoder.initialize(1.0 if strategy == "gaussian" else std, rng)
    if strategy == "perturbed_prior":
        noise = torch.randn(z.shape, generator=rng, dtype=z.dtype, device="cpu").to(z.device)
        z = z + perturb_std * noise
    elif strategy not in ("prior", "gaussian"):
        raise ValueError(f"Unknown initialization: {strategy}")
    return z.masked_fill(~decoder.mask, 0)


class LogitCoordinates:
    """Identity decoder used only by the analytical quadratic control."""

    @staticmethod
    def adjacency(logits):
        return logits


def quadratic_rollout(
    module, x, context, nodes, observed, decoder, initial, step, alpha, capture=None
):
    with torch.no_grad():
        center = module.predict_edges(x, context, nodes, observed=observed)

    def energy(_x, _context, z, _nodes):
        return 0.5 * (z - center).square().masked_fill(~decoder.mask, 0).sum(1)

    return refine(
        energy,
        x,
        context,
        nodes,
        step,
        alpha,
        initial=initial,
        capture=capture,
        decoder=LogitCoordinates(),
    )


def timed_prediction(
    module, x, context, nodes, observed, decoder, initial, step, alpha, quadratic=False
):
    if quadratic:
        return quadratic_rollout(
            module, x, context, nodes, observed, decoder, initial, step, alpha
        )[0]
    if module.kind == "baseline":
        with torch.no_grad():
            return module.predict_edges(x, context, nodes, observed=observed)
    return refine(
        module.energy(observed), x, context, nodes, step, alpha, initial=initial, decoder=decoder
    )[0]


def alignment(velocity, direction, mask):
    values = cosine(velocity, torch.as_tensor(direction), mask)
    return float(values.nanmean()) if values.isfinite().any() else None


def evaluate(
    module,
    loader,
    manager,
    output,
    steps,
    *,
    prior_only=False,
    seed=43,
    strategy="prior",
    perturb_std=0.25,
    alpha=None,
    quadratic=False,
):
    """Reuse one trajectory per batch and save paired arrays for later analysis."""
    module = manager.move(module).eval().requires_grad_(False)
    cfg = module.config["refinement"]
    alpha = cfg["step_size"] if alpha is None else alpha
    if quadratic and (module.kind != "baseline" or prior_only):
        raise ValueError("A direct checkpoint is required for the quadratic control")
    field_model = quadratic or module.kind == "ebt"
    budgets = [0] if prior_only or not field_model else sorted(set(steps))
    if not budgets or budgets[0] < 0 or alpha <= 0 or cfg["init_std"] <= 0:
        raise ValueError("Invalid inference schedule")
    rng = torch.Generator().manual_seed(seed)
    samples = defaultdict(list)
    inputs = defaultdict(list)
    times = dict.fromkeys(budgets, 0.0)
    if manager.accelerator == "cuda":
        torch.cuda.reset_peak_memory_stats(manager.device)
    for batch_idx, batch in enumerate(loader):
        x, context, nodes = manager.move(tuple(batch[k] for k in ("x", "context", "nodes")))
        observed = manager.move(batch.get("context_bonds"))
        decoder = module.decoder(context, nodes, observed)
        initial = initialize(decoder, cfg["init_std"], rng, strategy, perturb_std)
        if prior_only:
            trace = {0: (initial, None, None, 0.0, None)}
        elif quadratic:
            _, trace = quadratic_rollout(
                module,
                x,
                context,
                nodes,
                observed,
                decoder,
                initial,
                max(budgets),
                alpha,
                capture=range(max(budgets) + 1),
            )
        elif module.kind == "baseline":
            with torch.no_grad():
                logits = module.predict_edges(x, context, nodes, observed=observed)
            trace = {0: (logits, None, None, 0.0, None)}
        else:
            _, trace = refine(
                module.energy(observed),
                x,
                context,
                nodes,
                max(budgets),
                alpha,
                initial=initial,
                capture=range(max(budgets) + 1),
                decoder=decoder,
            )
        # Separate synchronized profiling from diagnostic captures and metrics.
        if not prior_only:
            for k in budgets:
                run = partial(
                    timed_prediction,
                    module,
                    x,
                    context,
                    nodes,
                    observed,
                    decoder,
                    initial,
                    k,
                    alpha,
                    quadratic,
                )
                if batch_idx == 0:
                    run()
                manager.synchronize()
                start = perf_counter()
                run()
                manager.synchronize()
                times[k] += perf_counter() - start
        labels = manager.move(batch["target"])[:, decoder.i, decoder.j]
        mask = decoder.mask
        for key, tensor in (
            ("x", x),
            ("context", context),
            ("nodes", nodes),
            ("initial", initial),
            ("labels", labels),
            ("mask", mask),
        ):
            inputs[key].append(tensor.cpu().numpy())
        if observed is not None:
            inputs["observed"].append(observed.cpu().numpy())
        for step, (z, energy, _, _, grad) in trace.items():
            nan = x.new_full((len(x),), torch.nan)
            velocity = -grad if grad is not None else torch.full_like(z, torch.nan)
            samples[step].append(
                (
                    z.cpu().numpy(),
                    velocity.cpu().numpy(),
                    (energy if energy is not None else nan).cpu().numpy(),
                )
            )
    if not inputs:
        raise ValueError("Evaluation loader is empty")
    arrays = {key: np.concatenate(items) for key, items in inputs.items()}
    digest = hashlib.sha256()
    for key in ("x", "context", "nodes", "labels", "mask", "initial"):
        digest.update(arrays[key].tobytes())
    y, mask, z0 = (arrays[key] for key in ("labels", "mask", "initial"))
    target = module.matching.target_logit_magnitude * (2 * y - 1)
    quality, gradient, graph_rows = [], [], []
    previous = None
    energy_reference = np.concatenate([batch[2] for batch in samples[min(samples)]])
    for step, values in sorted(samples.items()):
        z, v, energy = (np.concatenate(items) for items in zip(*values, strict=True))
        arrays[f"logits_{step}"], arrays[f"velocity_{step}"], arrays[f"energy_{step}"] = (
            z,
            v,
            energy,
        )
        valid = mask & np.isfinite(z)
        finite = int(np.count_nonzero(mask & ~np.isfinite(z)))
        metrics = link_metrics(z, y, valid) if valid.any() else {}
        p = np.exp(-np.logaddexp(0, -z[valid]))
        brier = float(((p - y[valid]) ** 2).mean()) if len(p) else None
        dist = float(((z[valid] - target[valid]) ** 2).mean()) if len(p) else None
        e = energy[np.isfinite(energy)]
        change = energy - energy_reference
        change = change[np.isfinite(change)]
        z_t, v_t, mask_t, y_t = map(torch.from_numpy, (z, v, mask, y))
        pos, neg = valid & (y == 1), valid & (y == 0)

        def fraction(selected):
            return float(selected.mean()) if selected.size else None

        has_field = np.isfinite(v[valid]).all() and valid.any()
        if previous is None:
            flips = flip_back = worsen = overshoot = None
        else:
            before, older = previous
            flips = fraction((z[valid] >= 0) != (before[valid] >= 0))
            worsen = fraction(((before[valid] >= 0) == y[valid]) & ((z[valid] >= 0) != y[valid]))
            overshoot = fraction(((before - target)[valid] * (z - target)[valid]) < 0)
            flip_back = (
                fraction(
                    ((z[valid] >= 0) == (older[valid] >= 0))
                    & ((z[valid] >= 0) != (before[valid] >= 0))
                )
                if older is not None
                else None
            )
        previous = (z, previous[0] if previous is not None else None)
        if step in budgets:
            quality.append(
                {
                    "step": step,
                    "ap": metrics.get("average_precision"),
                    "auc": metrics.get("roc_auc"),
                    "bce": metrics.get("bce"),
                    "brier": brier,
                    "mean_energy": float(e.mean()) if len(e) else None,
                    "mean_energy_change": float(change.mean()) if len(change) else None,
                    "target_mse": dist,
                    "nonfinite_logits": finite,
                    "seconds_per_graph": times[step] / len(y) if not prior_only else None,
                    "seconds_per_graph_per_step": times[step] / (len(y) * step)
                    if not prior_only and step
                    else None,
                    "flip_fraction": flips,
                    "flip_back_fraction": flip_back,
                    "correct_to_wrong_fraction": worsen,
                    "overshoot_fraction": overshoot,
                }
            )
            positive = fraction(v[pos] > 1e-6) if has_field else None
            negative = fraction(v[neg] < -1e-6) if has_field else None
            direction = target - (
                z0 if module.matching.gradient_matching_mode == "transport" else z
            )
            gradient.append(
                {
                    "step": step,
                    "positive_favorable": positive,
                    "negative_favorable": negative,
                    "balanced_accuracy": np.mean([s for s in (positive, negative) if s is not None])
                    if positive is not None or negative is not None
                    else None,
                    "near_zero": fraction(abs(v[valid]) <= 1e-6) if has_field else None,
                    "mean_norm": float(np.linalg.norm(np.where(mask, v, 0), axis=1).mean())
                    if has_field
                    else None,
                    "mean_absolute_update": float(alpha * abs(v[valid]).mean())
                    if has_field
                    else None,
                    "cosine_target": alignment(v_t, direction, mask_t) if has_field else None,
                    "cosine_bce": alignment(v_t, y_t - z_t.sigmoid(), mask_t)
                    if has_field
                    else None,
                    "matching_mse": float(
                        masked_mse(
                            v_t,
                            torch.from_numpy(direction),
                            mask_t,
                            y_t,
                            module.matching.matching_reduction,
                        )
                    )
                    if has_field
                    else None,
                    "nonfinite_velocity": int(np.count_nonzero(mask & ~np.isfinite(v)))
                    if not prior_only and field_model
                    else None,
                }
            )
        for i in range(len(y)):
            selected = valid[i]
            zz, yy = z[i, selected], y[i, selected]
            bce = float((np.logaddexp(0, zz) - yy * zz).mean()) if len(zz) else None
            ap = float(average_precision_score(yy, zz)) if yy.any() else None
            graph_rows.append(
                {
                    "graph": i,
                    "step": step,
                    "energy": float(energy[i]) if np.isfinite(energy[i]) else None,
                    "ap": ap,
                    "bce": bce,
                }
            )
    output.mkdir(parents=True, exist_ok=True)
    for file, records in (
        ("thinking_metrics.csv", quality),
        ("gradient_metrics.csv", gradient),
        ("graph_trajectories.csv", graph_rows),
    ):
        write_csv(output / file, records)
    np.savez_compressed(output / "trajectories.npz", **arrays)
    (output / "evaluation_identity.json").write_text(
        json.dumps(
            {
                "paired_sha256": digest.hexdigest(),
                "graphs": len(y),
                "initialization": strategy,
                "seed": seed,
                "step_size": alpha,
                "initial_abs_gt_target_fraction": float(
                    (abs(z0[mask]) > module.matching.target_logit_magnitude).mean()
                ),
                "cuda_peak_allocated": (
                    torch.cuda.max_memory_allocated(manager.device)
                    if manager.accelerator == "cuda"
                    else None
                ),
            },
            indent=2,
        )
    )
    return quality
