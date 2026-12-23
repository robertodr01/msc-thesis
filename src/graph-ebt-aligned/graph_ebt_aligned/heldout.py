"""Fit bond decoding on half of validation and evaluate on the other half."""

import argparse
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from graph_ebt_rwpe.completion import decode_bonds, graph_metrics, presence_logits
from graph_ebt_rwpe.data import MolecularDataModule
from graph_ebt_rwpe.experiment import write_csv, write_json
from graph_ebt_rwpe.utils.device import DeviceManager
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score
from tqdm.auto import tqdm

from graph_ebt_aligned.experiment import load_reference, materialize, provenance
from graph_ebt_aligned.sparse import diagnose, oracle_topk, threshold_sweep
from graph_ebt_aligned.training import load_aligned

BUDGETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
KEYS = ("positive", "correct", "wrong", "false", "errors", "exact", "connectivity_exact")


def stratified_halves(nodes, missing, seed):
    """Split every joint stratum in half, allocating odd extra rows globally."""
    rng = np.random.default_rng(seed)
    strata = np.column_stack((nodes, missing))
    left, right, remainder = [], [], []
    for key in np.unique(strata, axis=0):
        group = rng.permutation(np.flatnonzero((strata == key).all(1)))
        half = len(group) // 2
        left.extend(group[:half])
        right.extend(group[half : 2 * half])
        remainder.extend(group[2 * half :])
    odd = rng.permutation(remainder)
    return np.sort([*left, *odd[: len(odd) // 2]]), np.sort([*right, *odd[len(odd) // 2 :]])


def evaluate_pairs(logits, target, mask, cutoff):
    """One row per graph; None encodes indefinitely suppressing all proposals."""
    positive = (target > 0) & mask
    decoded = decode_bonds(logits, cutoff, mask)
    recovered = positive & (decoded > 0)
    correct = recovered & (decoded == target)
    false = (~positive & (decoded > 0)).sum(1)
    n = positive.sum(1)
    count = correct.sum(1)
    errors = ((decoded != target) & mask).sum(1)
    if not np.array_equal(errors - n, false - count):
        raise AssertionError("Wrong typed-error balance")
    connectivity_errors = n - recovered.sum(1) + false
    return (
        np.column_stack(
            (
                n,
                count,
                recovered.sum(1) - count,
                false,
                errors,
                errors == 0,
                connectivity_errors == 0,
            )
        ),
        correct,
        recovered,
    )


def metrics(values):
    positive, good, wrong, false, errors, exact, conn = values.mean(axis=-2).T
    tp = good + wrong

    def divide(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    return dict(
        no_bond_errors=positive,
        correct=good,
        wrong=wrong,
        false_bonds=false,
        errors=errors,
        excess_errors=false - good,
        recall=divide(tp, positive),
        precision=divide(tp, tp + false),
        f1=divide(2 * tp, positive + tp + false),
        exact=exact,
        connectivity_exact=conn,
        improved=(values[..., 4] < values[..., 0]).mean(axis=-1),
    )


def bootstrap(left, right, draws, seed):
    indices = np.random.default_rng(seed).integers(0, len(left), size=(draws, len(left)))
    a, b = metrics(left[indices]), metrics(right[indices])
    return [
        dict(
            metric=key,
            difference=float(metrics(right)[key] - metrics(left)[key]),
            lower=float(np.quantile(b[key] - a[key], 0.025)),
            upper=float(np.quantile(b[key] - a[key], 0.975)),
        )
        for key in a
    ]


def fingerprint(*arrays):
    checksum = hashlib.sha256()
    for array in arrays:
        checksum.update(array.tobytes())
    return checksum.hexdigest()


def inspect_records(records):
    x, observed, nodes = (
        np.concatenate([r[0][i].cpu().numpy() for r in records]) for i in range(3)
    )
    target = np.concatenate([r[-1].cpu().numpy() for r in records])
    mask = np.concatenate([r[1].mask.cpu().numpy() for r in records])
    sizes = nodes.sum(1)
    components = [
        connected_components(context[:n, :n], directed=False, return_labels=False)
        for context, n in zip(observed, sizes, strict=True)
    ]
    molecular_ids = [fingerprint(a, b, c) for a, b, c in zip(x, target, nodes, strict=True)]
    return target, mask, sizes, components, molecular_ids, fingerprint(x, observed, nodes, mask)


def ranking(logits, target, mask):
    values, _ = graph_metrics(logits, target, mask, 0.0)
    scores = presence_logits(logits)
    centered = logits.astype(np.float64)
    centered -= centered.max(axis=-1, keepdims=True)
    probability = np.exp(centered)
    probability /= probability.sum(axis=-1, keepdims=True)
    diagnostic_scores = presence_logits(centered)
    np.testing.assert_allclose(
        np.exp(-np.logaddexp(0.0, -diagnostic_scores[mask])),
        probability[..., 1:].sum(-1)[mask],
        atol=2e-6,
    )
    oracle = oracle_topk(logits, target, mask)
    oracle_macro = float(np.mean([r["recall_at_k"] for r in oracle]))
    return dict(
        ap=float(average_precision_score((target > 0)[mask], scores[mask])),
        mrr=float(np.nanmean(values["mrr"])),
        hits_at_1=float(np.nanmean(values["hits_at_1"])),
        oracle_recall_at_k=oracle_macro,
        oracle_recall_at_k_macro=oracle_macro,
        ce=float(np.average(values["task_loss"], weights=mask.sum(1))),
    )


def analyze_model(name, stages, target, mask, cal, test, cutoff):
    fits, cal_curve, eval_curve, by_step, rankings = {}, [], [], {}, []
    grids = {}
    for step, logits in stages.items():
        fit, curve = threshold_sweep(
            logits[cal], target[cal], mask[cal], cutoff, fp_budgets=BUDGETS
        )
        cal_curve.extend(dict(model=name, step=step, **row) for row in curve)
        fits[step] = {row["rule"]: row for row in fit}
        grids[step] = curve
        for rule, row in fits[step].items():
            if rule != "common" and row["predicted_bonds"] == 0:
                row["cutoff"] = None
    # Freeze all operating points before looking at evaluation metrics.
    selected = max(fits, key=lambda step: (fits[step]["max_f1"]["f1"], -step))
    primary_cutoff = fits[selected]["max_f1"]["cutoff"]
    min_error_step = min(fits, key=lambda step: (fits[step]["min_errors"]["errors"], step))
    selected_rules = {"max_f1": selected, "min_errors": min_error_step}
    for budget in BUDGETS:
        rule = f"fp_{budget:g}"
        selected_rules[rule] = max(fits, key=lambda step: (fits[step][rule]["recall"], -step))
    for step, logits in stages.items():
        z, y, valid = logits[test], target[test], mask[test]
        rankings.append(dict(model=name, step=step, **ranking(z, y, valid)))
        policies = [(key, row["cutoff"]) for key, row in fits[step].items()]
        policies.extend([("no_bond", None), ("frozen_selected_f1", primary_cutoff)])
        policies.extend(("curve", row["cutoff"]) for row in grids[step])
        for rule, threshold in policies:
            evaluated, _, _ = evaluate_pairs(z, y, valid, threshold)
            fit = fits[step].get(rule, {})
            eval_curve.append(
                dict(
                    model=name,
                    step=step,
                    rule=rule,
                    cutoff=threshold,
                    calibration_f1=fit.get("f1"),
                    calibration_false=fit.get("false_bonds"),
                    **metrics(evaluated),
                )
            )
            if rule in fits[step]:
                by_step[step, rule] = evaluated
    return fits, cal_curve, eval_curve, by_step, rankings, selected_rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ebt", "b0", "b2", "direct", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--accelerator", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=20261222)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--reference-split", type=Path)
    parser.add_argument("--landscape", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manager = DeviceManager({"accelerator": args.accelerator})
    print(f"Frozen validation on {manager.accelerator}, split seed {args.split_seed}", flush=True)
    reference = load_reference(args.ebt, manager)
    direct = load_reference(args.direct, manager)
    cfg = dict(reference.config["data"], num_workers=0)
    if not direct.typed or direct.kind != "baseline" or direct.config["seed"] != args.seed:
        raise ValueError("Expected the frozen typed baseline from the same seed")
    data = MolecularDataModule(cfg, args.seed)
    data.setup()
    records = materialize(data, "val", None, manager, direct)
    target, mask, nodes, components, ids, cohort_hash = inspect_records(records)
    missing = ((target > 0) & mask).sum(1)
    cal, test = stratified_halves(nodes, missing, args.split_seed)
    if len(cal) != 500 or len(test) != 500 or np.intersect1d(cal, test).size:
        raise ValueError("Expected two disjoint 500-molecule validation halves")
    if set(ids[i] for i in cal) & set(ids[i] for i in test):
        raise ValueError("Duplicate molecular representations across calibration and evaluation")
    cal_set = set(cal)
    if args.reference_split:
        with args.reference_split.open() as handle:
            reference_rows = list(csv.DictReader(handle))
        expected = {(int(r["graph"]), r["molecule_id"], r["subset"]) for r in reference_rows}
        actual = {
            (i, ids[i], "calibration" if i in cal_set else "evaluation") for i in range(len(target))
        }
        if actual != expected:
            raise ValueError("Reconstructed split differs from the original split")
    write_csv(
        args.output / "split.csv",
        [
            dict(
                graph=i,
                molecule_id=ids[i],
                subset="calibration" if i in cal_set else "evaluation",
                nodes=int(nodes[i]),
                missing_bonds=int(missing[i]),
                unknown_pairs=int(mask[i].sum()),
                observed_components=components[i],
            )
            for i in range(len(target))
        ],
    )
    cutoff = -0.8816981315612793
    config_tables, curves, outcomes, ranks, primary, graph_rows, strata = [], [], [], [], [], [], []
    selected_values, step3_values, dynamics_rows = {}, {}, []
    arguments = SimpleNamespace(
        ebt=args.ebt, direct=args.direct, aligned=args.b0, control_aligned=args.b2
    )
    info = provenance(arguments, manager, cfg)
    for name, path in tqdm((("B0", args.b0), ("B2", args.b2), ("Direct", None)), desc="Cohorts"):
        if path:
            model = manager.move(load_aligned(path)).eval().requires_grad_(False)
            if model.seed != args.seed or model.hparams.provenance["config"]["data"] != cfg:
                raise ValueError("Checkpoint uses a different seed or data configuration")
            landscape = []
            diagnostics = (
                (test, model.optimization.get("positive_weight", 0.5), landscape)
                if args.landscape
                else None
            )
            stages, y, valid, _, modulation = diagnose(
                records, model, args.seed, cutoff, landscape=diagnostics
            )
            if args.landscape:
                test_ids = set(test)
                for row in landscape:
                    energies = [
                        r["energy"]
                        for r in modulation
                        if r["step"] == row["step"] and r["graph"] in test_ids
                    ]
                    row["energy"] = float(np.mean(energies)) if energies else None
                    dynamics_rows.append(dict(model=name, **row))
            np.testing.assert_array_equal(y, target)
            np.testing.assert_array_equal(valid, mask)
            if name == "B0":
                initial = stages[0]
            else:
                np.testing.assert_array_equal(stages[0], initial)
        else:
            stages = {0: np.concatenate([r[2].cpu().numpy() for r in records])}
        fits, curve, results, values, scores, selected = analyze_model(
            name, stages, target, mask, cal, test, cutoff
        )
        config_tables.extend(
            dict(model=name, step=step, **row)
            for step, rules in fits.items()
            for row in rules.values()
        )
        curves.extend(curve)
        outcomes.extend(results)
        ranks.extend(scores)
        primary.extend(row for row in results if selected.get(row["rule"]) == row["step"])
        selected_values[name] = {rule: values[step, rule] for rule, step in selected.items()}
        if 3 in stages:
            step3_values[name] = {rule: values[3, rule] for rule in selected}
        for rule, step in selected.items():
            threshold = fits[step][rule]["cutoff"]
            vals, correct, recovered = evaluate_pairs(
                stages[step][test], target[test], mask[test], threshold
            )
            for i, graph in enumerate(test):
                graph_rows.append(
                    dict(
                        model=name,
                        rule=rule,
                        step=step,
                        graph=int(graph),
                        **dict(zip(KEYS, map(int, vals[i]), strict=True)),
                    )
                )
            for key, group in (
                ("missing_bonds", np.minimum(missing[test], 3)),
                ("atoms", nodes[test]),
                ("unknown_pairs", mask[test].sum(1)),
                ("observed_components", np.array(components)[test]),
            ):
                for level in np.unique(group):
                    match = group == level
                    strata.append(
                        dict(
                            model=name,
                            rule=rule,
                            step=step,
                            stratum=key,
                            level=int(level),
                            n=int(match.sum()),
                            **metrics(vals[match]),
                        )
                    )
            for t in range(1, 5):
                take = (target[test] == t) & mask[test]
                n = int(take.sum())
                strata.append(
                    dict(
                        model=name,
                        rule=rule,
                        step=step,
                        stratum="bond_type",
                        level=t,
                        n=n,
                        recall=float((take & recovered).sum() / n) if n else None,
                        correct=float((take & correct).sum() / n) if n else None,
                    )
                )
    comparisons = [
        dict(comparison=comparison, rule=rule, **row)
        for comparison, table in (
            ("calibration_selected", selected_values),
            ("step_3", step3_values),
        )
        for rule, left in table["B0"].items()
        for row in bootstrap(left, table["B2"][rule], args.bootstrap, args.split_seed)
    ]
    for model, rules in selected_values.items():
        for rule, values in rules.items():
            baseline = values.copy()
            baseline[:, 1:4] = 0
            baseline[:, 4] = baseline[:, 0]
            baseline[:, 5:] = (baseline[:, 0] == 0)[:, None]
            comparisons.extend(
                dict(comparison=f"{model}_vs_no_bond", rule=rule, **row)
                for row in bootstrap(baseline, values, args.bootstrap, args.split_seed)
                if row["metric"] in {"errors", "exact", "connectivity_exact"}
            )
    for name, rows in (
        ("calibration_thresholds", config_tables),
        ("calibration_curves", curves),
        ("evaluation", outcomes),
        ("ranking", ranks),
        ("selected", primary),
        ("graphs", graph_rows),
        ("strata", strata),
        ("bootstrap", comparisons),
        ("landscape", dynamics_rows),
    ):
        write_csv(args.output / f"{name}.csv", rows)
    checks = provenance(arguments, manager, cfg)
    if info["checkpoints"] != checks["checkpoints"]:
        raise RuntimeError("Checkpoint changed during the analysis")
    write_json(
        args.output / "run.json",
        info
        | dict(
            validation_only=True,
            split_seed=args.split_seed,
            seed=args.seed,
            bootstrap=args.bootstrap,
            cohort_hash=cohort_hash,
            primary_rule="max_f1",
            fp_budgets=BUDGETS,
            reference_split=str(args.reference_split) if args.reference_split else None,
            calibration_count=len(cal),
            evaluation_count=len(test),
            primary_selection="maximize calibration F1, break ties towards fewer steps",
            fp_selection="maximize calibration recall within budget, then prefer fewer steps",
        ),
    )


if __name__ == "__main__":
    main()
