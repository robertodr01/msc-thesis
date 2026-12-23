"""Validation-only factorial or edge checkpoint comparison."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from graph_ebt_aligned.experiment import load_reference, materialize, provenance
from graph_ebt_aligned.heldout import analyze_model, inspect_records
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ebt", "split", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument(
        "--model", nargs=2, action="append", required=True, metavar=("NAME", "PATH")
    )
    parser.add_argument("--factorial", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--pool-steps", type=int, nargs="+")
    parser.add_argument("--save-trajectories", action="store_true")
    parser.add_argument("--accelerator", default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manager = DeviceManager({"accelerator": args.accelerator})
    reference = load_reference(args.ebt, manager)
    cfg = dict(reference.config["data"], num_workers=0)
    data = MolecularDataModule(cfg, 42)
    data.setup()
    records = materialize(data, "val", None, manager, None)
    _, _, _, _, ids, fingerprint = inspect_records(records)
    with args.split.open() as handle:
        split = list(csv.DictReader(handle))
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
        if module.seed != 42 or module.hparams.provenance["config"]["data"] != cfg:
            raise ValueError("Checkpoint does not use the same validation cohort")
        info = provenance(
            SimpleNamespace(ebt=args.ebt, direct=None, aligned=Path(path), control_aligned=None),
            manager,
            cfg,
        )
        runs.append(dict(name=name, **info, parameters=sum(p.numel() for p in module.parameters())))
        for ablation, overrides in (FACTORS if args.factorial else {"native": {}}).items():
            print(f"{name} {ablation} on {manager.accelerator}", flush=True)
            details = []
            raw = {} if args.save_trajectories else None
            z, target, mask, _, modulation = diagnose(
                records,
                module,
                42,
                cutoff,
                overrides=overrides,
                landscape=(evaluation, 0.5, details),
                raw=raw,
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
            fits, _, results, _, ranks, selected = analyze_model(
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
            if args.verify and not args.factorial:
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
                        500042,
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
    for name, rows in tables.items():
        write_csv(args.output / f"{name}.csv", rows)
    write_json(args.output / "run.json", dict(runs=runs, cohort=fingerprint, split=str(args.split)))


if __name__ == "__main__":
    main()
