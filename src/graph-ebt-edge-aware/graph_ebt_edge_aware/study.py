"""Validation-only factorial or edge checkpoint comparison."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from graph_ebt_aligned.experiment import load_reference, materialize, provenance
from graph_ebt_aligned.heldout import (
    KEYS,
    analyze_model,
    bootstrap,
    inspect_records,
    stratified_halves,
)
from graph_ebt_aligned.sparse import diagnose
from graph_ebt_aligned.training import load_aligned
from graph_ebt_aligned.verification import gaussian_verification
from graph_ebt_rwpe.data import MolecularDataModule
from graph_ebt_rwpe.experiment import write_csv, write_json
from graph_ebt_rwpe.utils.device import DeviceManager
from torch.utils.data import Subset

FACTORS = dict(
    D0={},
    D1={"norm_state": False},
    D2={"energy_temperature": 0.0},
    D3={"norm_state": False, "energy_temperature": 0.0},
)


LONG_BUDGETS = (0, 1, 2, 3, 4, 8, 16, 32, 64)
SWEEP = FACTORS | {
    "alpha-quarter": {"alpha": 0.25},
    "alpha-half": {"alpha": 0.5},
    "alpha-double": {"alpha": 2.0},
    "langevin-first": {"noise_eval": 1.0, "first_noise_only": True},
    "langevin-every": {"noise_eval": 1.0},
}


def paired_intervals(rows, seed):
    groups = {}
    for row in rows:
        key = row["model"], row["ablation"], row["rule"]
        groups.setdefault(key, {})[row["graph"]] = [row[k] for k in KEYS]
    for (model, ablation, rule), group in groups.items():
        ids = sorted(group)
        values = np.array([group[i] for i in ids])
        baseline = np.zeros_like(values)
        baseline[:, 0] = values[:, 0]
        baseline[:, 4] = values[:, 0]
        baseline[:, 5:] = (values[:, 0] == 0)[:, None]
        comparisons = [(f"{model}-no_bond", baseline)]
        if model == "E2" and ("E0", ablation, rule) in groups:
            control = groups["E0", ablation, rule]
            if sorted(control) != ids:
                raise ValueError("Unpaired evaluation rows")
            comparisons.append(("E2-E0", np.array([control[i] for i in ids])))
        for comparison, left in comparisons:
            if not np.array_equal(left[:, 0], values[:, 0]):
                raise ValueError("Different missing-bond labels across models")
            for row in bootstrap(left, values, 5000, seed):
                yield dict(comparison=comparison, ablation=ablation, rule=rule, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ebt", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument(
        "--model", nargs=2, action="append", required=True, metavar=("NAME", "PATH")
    )
    parser.add_argument("--split", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=SWEEP)
    parser.add_argument("--paired-bootstrap", action="store_true")
    parser.add_argument("--factorial", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--pool-steps", type=int, nargs="+")
    parser.add_argument("--save-trajectories", action="store_true")
    parser.add_argument("--accelerator", default="cpu")
    args = parser.parse_args()
    if args.variants and not args.thinking:
        parser.error("--variants requires --thinking")
    args.output.mkdir(parents=True, exist_ok=False)
    manager = DeviceManager({"accelerator": args.accelerator})
    reference = load_reference(args.ebt, manager)
    cfg = dict(reference.config["data"], num_workers=0)
    data = MolecularDataModule(cfg, args.seed)
    data.setup()
    records = materialize(data, "val", None, manager, None)
    target, mask, nodes, _, ids, fingerprint = inspect_records(records)
    if args.split:
        with args.split.open() as handle:
            split = list(csv.DictReader(handle))
    else:
        if args.seed == 42:
            parser.error("Pass the original split for seed 42")
        calibration, _ = stratified_halves(nodes, ((target > 0) & mask).sum(1), 20261222)
        calibration_ids = set(calibration)
        split = [
            dict(
                graph=i,
                molecule_id=item,
                subset="calibration" if i in calibration_ids else "evaluation",
            )
            for i, item in enumerate(ids)
        ]
    write_csv(args.output / "split.csv", split)
    if len(split) != len(ids) or {int(r["graph"]) for r in split} != set(range(len(ids))):
        raise ValueError("Invalid split coverage")
    for row in split:
        if row["molecule_id"] != ids[int(row["graph"])]:
            raise ValueError("Validation fingerprint mismatch")
    cal, evaluation = [
        np.array(sorted(int(r["graph"]) for r in split if r["subset"] == key))
        for key in ("calibration", "evaluation")
    ]
    if len(cal) != 500 or len(evaluation) != 500:
        raise ValueError("Expected the original 500/500 split")
    tables = {}
    runs = []
    cutoff = -0.8816981315612793
    for name, path in args.model:
        module = manager.move(load_aligned(path)).eval().requires_grad_(False)
        if module.seed != args.seed or module.hparams.provenance["config"]["data"] != cfg:
            raise ValueError("Checkpoint does not use the same validation cohort")
        info = provenance(
            SimpleNamespace(ebt=args.ebt, direct=None, aligned=Path(path), control_aligned=None),
            manager,
            cfg,
        )
        runs.append(dict(name=name, **info, parameters=sum(p.numel() for p in module.parameters())))
        settings = SWEEP if args.thinking else FACTORS if args.factorial else {"native": {}}
        for ablation, overrides in settings.items():
            if args.variants and ablation not in args.variants:
                continue
            print(f"{name} {ablation} on {manager.accelerator}", flush=True)
            details = []
            raw = {} if args.save_trajectories else None
            extra = {"budgets": LONG_BUDGETS} if args.thinking else {}
            z, target, mask, _, modulation = diagnose(
                records,
                module,
                args.seed,
                cutoff,
                overrides=overrides,
                landscape=(evaluation, 0.5, details),
                raw=raw,
                **extra,
            )
            if raw is not None:
                np.savez_compressed(args.output / f"{name}-{ablation}-states.npz", **raw)
            eval_set = set(evaluation)
            for row in details:
                energies = [
                    r["energy"]
                    for r in modulation
                    if r["step"] == row["step"] and r["graph"] in eval_set
                ]
                row["energy"] = float(np.mean(energies)) if energies else None
            fits, _, results, graph_values, ranks, selected = analyze_model(
                name, z, target, mask, cal, evaluation, cutoff
            )
            rows = dict(
                landscape=details,
                evaluation=results,
                ranking=ranks,
                selected=[row for row in results if selected.get(row["rule"]) == row["step"]],
                calibration=[
                    dict(step=step, rule=rule, **{k: v for k, v in row.items() if k != "rule"})
                    for step, rules in fits.items()
                    for rule, row in rules.items()
                ],
            )
            if args.paired_bootstrap:
                rows["paired_graphs"] = [
                    dict(
                        rule=rule,
                        graph=int(graph),
                        **dict(zip(KEYS, map(int, values), strict=True)),
                    )
                    for rule, step in selected.items()
                    for graph, values in zip(evaluation, graph_values[step, rule], strict=True)
                ]
            if args.verify and not (args.factorial or args.thinking):
                subset = SimpleNamespace(
                    cfg=cfg, splits={"val": Subset(data.splits["val"], evaluation.tolist())}
                )
                pool_records = materialize(subset, "val", None, manager, None)
                rows["verification"], rows["verification_graphs"] = [], []
                for step in args.pool_steps or [selected["fp_0.05"]]:
                    threshold = fits[step]["fp_0.05"]["cutoff"]
                    summary, graphs = gaussian_verification(
                        pool_records,
                        module,
                        float("inf") if threshold is None else threshold,
                        500000 + args.seed,
                        step,
                        False,
                    )
                    rows["verification"].extend(dict(step=step, **row) for row in summary)
                    rows["verification_graphs"].extend(
                        dict(step=step, **(row | {"graph": int(evaluation[row["graph"]])}))
                        for row in graphs
                    )
            for table, entries in rows.items():
                tables.setdefault(table, []).extend(
                    dict(model=name, ablation=ablation) | row for row in entries
                )
    if args.paired_bootstrap:
        tables["paired_bootstrap"] = list(paired_intervals(tables["paired_graphs"], 20261222))
    if args.thinking:
        choices = []
        for model, _ in args.model:
            for rule in ("min_errors", "fp_0.05"):
                candidates = [
                    r for r in tables["calibration"] if r["model"] == model and r["rule"] == rule
                ]
                best = min(
                    candidates,
                    key=lambda r: (
                        r["errors"] if rule == "min_errors" else -r["recall"],
                        r["step"],
                        r["ablation"],
                    ),
                )
                choices.extend(
                    r
                    for r in tables["selected"]
                    if all(r[k] == best[k] for k in ("model", "rule", "step", "ablation"))
                )
        tables["calibration_choices"] = choices
    for name, rows in tables.items():
        write_csv(args.output / f"{name}.csv", rows)
    write_json(
        args.output / "run.json",
        dict(
            runs=runs,
            cohort=fingerprint,
            split=str(args.split),
            seed=args.seed,
            split_seed=20261222,
            thinking=args.thinking,
        ),
    )


if __name__ == "__main__":
    main()
