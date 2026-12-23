"""Validation-only diagnostics for sparse typed completion."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from graph_ebt_rwpe.completion import predicted_types, presence_logits
from graph_ebt_rwpe.data import MolecularDataModule
from graph_ebt_rwpe.experiment import write_csv, write_json
from graph_ebt_rwpe.utils.device import DeviceManager
from scipy.special import softmax
from sklearn.metrics import average_precision_score
from tqdm.auto import tqdm

from graph_ebt_aligned.dynamics import Dynamics, initialize, refine, train_marginal
from graph_ebt_aligned.experiment import STEPS, load_reference, materialize, provenance
from graph_ebt_aligned.training import load_aligned


def threshold_sweep(logits, target, mask, cutoff, *, fp_budgets=()):
    """Use all observed scores to select optima, saving a compact quantile curve."""
    scores = presence_logits(logits)
    types = predicted_types(logits)
    positive = target > 0
    active = scores[mask].astype(np.float64)
    labels = positive[mask]
    correct = ((types == target) & positive)[mask]
    order = np.argsort(active)
    active = active[order]
    above_max = np.nextafter(scores[mask].max(), scores.dtype.type(np.inf))
    thresholds = np.unique(np.r_[active, float(above_max), cutoff])
    start = np.searchsorted(active, thresholds)

    def counts(values):
        return np.r_[np.cumsum(values[order][::-1])[::-1], 0][start]

    tp = counts(labels)
    fp = len(active) - start - tp
    missing = labels.sum() - tp
    wrong = tp - counts(correct)
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + missing)

    def exact(typed):
        lower = np.where(mask & ~positive, scores, -np.inf).max(1)
        upper = np.where(mask & positive, scores, np.inf).min(1)
        feasible = lower < upper
        if typed:
            feasible &= ((types == target) | ~positive | ~mask).all(1)
        return (
            np.searchsorted(np.sort(lower[feasible]), thresholds)
            - np.searchsorted(np.sort(upper[feasible]), thresholds)
        ) / len(target)

    typed = exact(True)
    connectivity = exact(False)
    ap = average_precision_score(labels, scores[mask]) if labels.any() else 0.0
    chosen = {
        "common": np.searchsorted(thresholds, cutoff),
        "min_errors": len(thresholds) - 1 - np.argmin((missing + fp + wrong)[::-1]),
        "max_f1": len(thresholds) - 1 - np.argmax(f1[::-1]),
        "max_exact": len(thresholds) - 1 - np.argmax(typed[::-1]),
    }
    if fp_budgets:
        chosen["min_connectivity_errors"] = len(thresholds) - 1 - np.argmin((missing + fp)[::-1])
        for budget in fp_budgets:
            eligible = np.flatnonzero(fp <= budget * len(target))
            # On ties, a higher cutoff predicts fewer bonds and fewer false positives.
            chosen[f"fp_{budget:g}"] = eligible[-1 - np.argmax(tp[eligible[::-1]])]
    curve = set(np.searchsorted(thresholds, np.quantile(active, np.linspace(0, 1, 201))))
    curve.add(len(thresholds) - 1)

    def row(i):
        return dict(
            cutoff=float(thresholds[i]),
            precision=float(tp[i] / max(1, tp[i] + fp[i])),
            recall=float(tp[i] / max(1, labels.sum())),
            f1=float(f1[i]),
            average_precision=float(ap),
            specificity=float(1 - fp[i] / max(1, (~labels).sum())),
            missing_bonds=float(missing[i] / len(target)),
            false_bonds=float(fp[i] / len(target)),
            wrong_types=float(wrong[i] / len(target)),
            errors=float((missing[i] + fp[i] + wrong[i]) / len(target)),
            connectivity_exact=float(connectivity[i]),
            typed_exact=float(typed[i]),
            predicted_bonds=float((tp[i] + fp[i]) / len(target)),
            no_bond_errors=float(labels.sum() / len(target)),
            excess_errors=float((fp[i] + wrong[i] - tp[i]) / len(target)),
        )

    return [dict(rule=k, **row(i)) for k, i in chosen.items()], [row(i) for i in sorted(curve)]


def oracle_topk(logits, target, mask, *, random_seed=None):
    scores = presence_logits(logits)
    if random_seed is not None:
        scores = np.random.default_rng(random_seed).random(scores.shape)
    positive = (target > 0) & mask
    k = positive.sum(1)
    order = np.argsort(-np.where(mask, scores, -np.inf), axis=1, kind="stable")
    selected = (np.argsort(order, axis=1) < k[:, None]) & mask
    recovered = (selected & positive).sum(1)
    types = (
        predicted_types(logits)
        if random_seed is None
        else np.random.default_rng(random_seed + 1).integers(1, 5, size=target.shape)
    )
    typed = (selected & positive & (types == target)).sum(1)
    return [
        dict(
            graph=i,
            k=int(n),
            recall_at_k=r / n,
            precision_at_k=r / n,
            typed_accuracy=t / n,
            type_accuracy_given_recovered=t / r if r else None,
            connectivity_errors=int(2 * (n - r)),
            connectivity_exact=int(r == n),
            typed_exact=int(t == n),
        )
        for i, (n, r, t) in enumerate(zip(k, recovered, typed, strict=True))
        if n
    ]


def class_statistics(current, following, target, mask, cutoff, mode):
    z, gz, gp, update = current
    p, q = softmax(z, axis=-1), softmax(following, axis=-1)
    labels = np.eye(z.shape[-1])[target]
    task = p - labels
    gradient = gp if mode == "official_ebt_gradient" else gz
    local_task = softmax(p, axis=-1) - labels if mode == "official_ebt_gradient" else task
    ce = -np.log(np.maximum((p * labels).sum(-1), 1e-30))
    p_delta = p[..., 0] - q[..., 0]
    target_delta = ((q - p) * labels).sum(-1)
    before, after = presence_logits(z), presence_logits(following)
    rows = []
    for label, group in (
        ("positive", target > 0),
        ("negative", target == 0),
        *((f"class_{i}", target == i) for i in range(5)),
    ):
        take = mask & group
        if not take.any():
            continue
        vector, tangent = gradient[take], local_task[take]
        magnitudes = np.linalg.norm(vector, axis=-1)
        denom = magnitudes * np.linalg.norm(tangent, axis=-1)
        arg = denom > 0
        dot = (vector * tangent).sum(-1)
        rows.append(
            dict(
                group=label,
                pairs=int(take.sum()),
                ce=float(ce[take].mean()),
                gradient_norm=float(magnitudes.mean()),
                update_norm=float(np.linalg.norm(update[take], axis=-1).mean()),
                ce_cosine=float((dot[arg] / denom[arg]).mean()) if arg.any() else None,
                presence_delta=float(p_delta[take].mean()),
                target_probability_delta=float(target_delta[take].mean()),
                favorable_fraction=float((target_delta[take] > 0).mean()),
                suppressed_fraction=float(((before >= cutoff) & (after < cutoff))[take].mean()),
                mean_presence=float((1 - p[..., 0])[take].mean()),
            )
        )
    return rows


def diagnose(
    records,
    module,
    seed,
    cutoff,
    *,
    oracle=None,
    overrides=None,
    landscape=None,
    raw=None,
    budgets=STEPS,
):
    snapshots = {i: [] for i in range(max(budgets) + 1)}
    target_rows, mask_rows, modulation = [], [], []
    effective_alpha = {i: [] for i in snapshots} if landscape is not None else None
    noise_rows = {i: [] for i in snapshots} if landscape is not None else None
    rng = torch.Generator().manual_seed(seed + 1)
    for batch, (inputs, candidate, _, target) in enumerate(tqdm(records, desc="Frozen refinement")):
        spec = replace(
            module.spec, **({"steps": max(budgets), "noise_eval": 0} | (overrides or {}))
        )
        alpha = (
            module.alpha
            if "alpha" not in (overrides or {})
            else module.alpha.new_tensor(spec.alpha)
        )
        norm = module.norm if spec.norm_state else None
        initial = initialize(
            candidate,
            rng,
            method=spec.initial,
            std=module.optimization["init_std"],
            marginal=module.marginal,
        )
        options = {}
        if oracle:
            spec, norm = Dynamics(steps=max(budgets)), None
            options = {"oracle_target": target}
            if oracle == "balanced":
                options["oracle_positive_weight"] = 0.5
        _, history = refine(
            module.network,
            inputs,
            initial,
            spec,
            rng=torch.Generator().manual_seed(seed + 50000 + batch),
            diagnostics=True,
            alpha=alpha,
            norm=norm,
            **options,
        )
        offset = sum(len(t) for t in target_rows)
        target_rows.append(target.cpu().numpy())
        mask_rows.append(candidate.mask.cpu().numpy())
        for step, state in history.items():
            snapshots[step].append(
                tuple(
                    t.cpu().numpy()
                    for t in (state.logits, state.grad_logit, state.grad_probability, state.update)
                )
            )
            if step not in budgets and effective_alpha is None:
                continue
            nodes = inputs[-1].sum(-1)
            valid = (nodes * (nodes - 1) / 2).clamp_min(1)
            ratio = (
                (state.energy / valid / spec.energy_temperature).clamp(-10, 10).exp()
                if spec.energy_temperature
                else torch.ones_like(state.energy)
            )
            if effective_alpha is not None:
                scale = ratio * alpha
                if spec.alpha_scope == "pair" and spec.energy_temperature:
                    with torch.no_grad():
                        _, pair = module.network.energy_terms(
                            *inputs[:2],
                            candidate.from_probabilities(state.logits.softmax(-1)),
                            inputs[-1],
                        )
                    scale = (
                        alpha * (pair[:, candidate.i, candidate.j] / spec.energy_temperature).exp()
                    )
                effective_alpha[step].append(scale.detach().cpu().numpy())
            if noise_rows is not None:
                noise_rows[step].append(state.noise.cpu().numpy())
            values = (
                nodes,
                valid,
                candidate.mask.sum(-1),
                state.energy,
                ratio,
                ratio * alpha,
                state.grad_logit.flatten(1).norm(dim=1),
                state.grad_probability.flatten(1).norm(dim=1),
                state.update.flatten(1).norm(dim=1),
            )
            for index, row in enumerate(zip(*(t.cpu().tolist() for t in values), strict=True)):
                modulation.append(
                    dict(
                        graph=offset + index,
                        step=step,
                        batch=batch,
                        **dict(
                            zip(
                                (
                                    "nodes",
                                    "valid_pairs",
                                    "unknown_pairs",
                                    "energy",
                                    "alpha_ratio",
                                    "effective_alpha",
                                    "logit_gradient_norm",
                                    "ambient_gradient_norm",
                                    "update_norm",
                                ),
                                row,
                                strict=True,
                            )
                        ),
                    )
                )
    target = np.concatenate(target_rows)
    mask = np.concatenate(mask_rows)
    snapshots = {
        step: tuple(np.concatenate(t) for t in zip(*parts, strict=True))
        for step, parts in snapshots.items()
    }
    if landscape is not None:
        from graph_ebt_aligned.landscape import landscape_rows

        indices, weight, destination = landscape
        scales = {step: np.concatenate(parts) for step, parts in effective_alpha.items()}
        decomposition = scales if not spec.noise_eval else None
        gain = norm.weight.detach().cpu().numpy() if norm is not None else None
        if raw is not None:
            raw["mask"] = mask[indices]
            raw["alpha_nominal"] = np.asarray(float(alpha.detach().cpu()))
            for step in budgets:
                for key, tensor in zip(
                    ("logits", "grad_logit", "grad_probability", "update"),
                    snapshots[step],
                    strict=True,
                ):
                    raw[f"{step}_{key}"] = tensor[indices]
                raw[f"{step}_effective_alpha"] = scales[step][indices]
            if gain is not None:
                raw["rmsnorm_gain"] = gain
        details = landscape_rows(
            snapshots,
            target,
            mask,
            spec.mode,
            indices,
            weight,
            scales=decomposition,
            gain=gain,
            noise={i: np.concatenate(v) for i, v in noise_rows.items()},
            cutoff=cutoff,
        )
        from graph_ebt_rwpe.completion import decode_bonds

        energies = {step: [] for step in snapshots}
        for row in modulation:
            energies[row["step"]].append(row["energy"])
        for row in details[:-1]:
            step = row["step"]
            old = decode_bonds(snapshots[step][0], cutoff, mask)
            new = decode_bonds(snapshots[step + 1][0], cutoff, mask)
            change = (((new != target) & mask).sum(1) - ((old != target) & mask).sum(1))[indices]
            decrease = (np.array(energies[step + 1]) < np.array(energies[step]))[indices]
            row["energy_decrease_fraction"] = float(decrease.mean())
            row["improved_given_energy_decrease"] = (
                float((change[decrease] < 0).mean()) if decrease.any() else None
            )
            row["worsened_given_energy_decrease"] = (
                float((change[decrease] > 0).mean()) if decrease.any() else None
            )
        destination.extend(details)
    active = {step: snapshots[step][0] for step in budgets}
    stats = []
    for step in budgets:
        current = snapshots[step]
        following = snapshots[min(step + 1, max(budgets))][0]
        if step < max(budgets):
            stats.extend(
                dict(step=step, **row)
                for row in class_statistics(current, following, target, mask, cutoff, spec.mode)
            )
    return active, target, mask, stats, modulation


def save_scores(path, logits_by_step, target, mask, cutoff, seed, *, random_baseline=False):
    path.mkdir(parents=True, exist_ok=True)
    threshold_rows, curve, ranking, distributions, calibration = [], [], [], [], []
    for step, logits in logits_by_step.items():
        choices, pr = threshold_sweep(logits, target, mask, cutoff)
        threshold_rows.extend(dict(step=step, **row) for row in choices)
        curve.extend(dict(step=step, **row) for row in pr)
        ranking.extend(
            dict(step=step, method="score", **row) for row in oracle_topk(logits, target, mask)
        )
        if random_baseline:
            ranking.extend(
                dict(step=step, method="random", **row)
                for row in oracle_topk(logits, target, mask, random_seed=seed)
            )
        probs = softmax(logits[mask], axis=-1)
        presence = 1 - probs[:, 0]
        scores = presence_logits(logits)[mask]
        labels = target[mask]
        for cls in range(5):
            take = labels == cls
            if take.any():
                for quantile in np.linspace(0, 1, 21):
                    distributions.append(
                        dict(
                            step=step,
                            target_class=cls,
                            quantile=float(quantile),
                            count=int(take.sum()),
                            score=float(np.quantile(scores[take], quantile)),
                            **{
                                f"prob_{i}": float(np.quantile(probs[take, i], quantile))
                                for i in range(5)
                            },
                        )
                    )
        for index in range(10):
            take = (presence >= index / 10) & (np.minimum((presence * 10).astype(int), 9) == index)
            if take.any():
                calibration.append(
                    dict(
                        step=step,
                        bin=index,
                        pairs=int(take.sum()),
                        probability=float(presence[take].mean()),
                        frequency=float((labels[take] > 0).mean()),
                    )
                )
        calibration.append(
            dict(
                step=step,
                bin=-1,
                pairs=len(labels),
                probability=float(presence.mean()),
                frequency=float((labels > 0).mean()),
                expected_bonds=float(presence.sum() / len(target)),
                brier=float(np.square(presence - (labels > 0)).mean()),
                entropy=float(-(probs * np.log(np.maximum(probs, 1e-30))).sum(1).mean()),
            )
        )
    for name, rows in (
        ("thresholds", threshold_rows),
        ("precision_recall", curve),
        ("oracle_topk", ranking),
        ("distributions", distributions),
        ("calibration", calibration),
    ):
        write_csv(path / f"{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ebt", type=Path, required=True)
    parser.add_argument("--direct", type=Path)
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cutoff", type=float, default=-0.8816981315612793)
    parser.add_argument("--oracles", action="store_true")
    parser.add_argument("--disable-rmsnorm", action="store_true")
    parser.add_argument("--disable-energy-scale", action="store_true")
    args = parser.parse_args()
    args.control_aligned = None
    manager = DeviceManager({"accelerator": args.accelerator})
    print(f"Frozen validation on {manager.accelerator}, seed {args.seed}", flush=True)
    model = load_reference(args.ebt, manager)
    cfg = dict(model.config["data"], num_workers=0)
    data = MolecularDataModule(cfg, args.seed)
    data.setup()
    direct = load_reference(args.direct, manager) if args.direct else None
    records = materialize(data, "val", None, manager, direct)
    args.output.mkdir(parents=True, exist_ok=False)
    info = provenance(args, manager, dict(data=cfg, cutoff=args.cutoff, budgets=STEPS))
    if args.aligned:
        overrides = {}
        if args.disable_rmsnorm:
            overrides["norm_state"] = False
        if args.disable_energy_scale:
            overrides["energy_temperature"] = 0.0
        info["diagnostic_overrides"] = overrides
        module = manager.move(load_aligned(args.aligned, direct)).eval().requires_grad_(False)
        info["dynamics"] = asdict(module.spec)
        info["rmsnorm_weight"] = module.norm.weight.cpu().tolist() if module.norm else None
        for oracle in (None, "original", "balanced") if args.oracles else (None,):
            dest = args.output / f"oracle_{oracle}" if oracle else args.output
            logits, target, mask, stats, modulation = diagnose(
                records, module, args.seed, args.cutoff, oracle=oracle, overrides=overrides
            )
            save_scores(dest, logits, target, mask, args.cutoff, args.seed, random_baseline=True)
            write_csv(dest / "gradients.csv", stats)
            write_csv(dest / "modulation.csv", modulation)
    else:
        target = np.concatenate([r[-1].cpu().numpy() for r in records])
        mask = np.concatenate([r[1].mask.cpu().numpy() for r in records])
    if direct is not None:
        logits = np.concatenate([r[2].cpu().numpy() for r in records])
        save_scores(args.output / "direct", {0: logits}, target, mask, args.cutoff, args.seed)
    if not args.aligned:
        prior, counts = train_marginal(data.splits["train"])
        logits = np.broadcast_to(prior.log().numpy(), (*target.shape, 5))
        save_scores(args.output / "marginal", {0: logits}, target, mask, args.cutoff, args.seed)
        info["training_marginal"] = prior.tolist()
        info["smoothed_counts"] = counts.tolist()
    write_json(args.output / "run.json", info)


if __name__ == "__main__":
    main()
