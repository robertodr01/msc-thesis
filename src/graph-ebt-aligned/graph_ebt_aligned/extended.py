"""Summarize the continuation traces and verify calibration-selected checkpoints."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from graph_ebt_rwpe.data import MolecularDataModule
from graph_ebt_rwpe.experiment import write_csv, write_json
from graph_ebt_rwpe.utils.device import DeviceManager
from torch.utils.data import Subset
from tqdm.auto import tqdm

from graph_ebt_aligned.experiment import load_reference, materialize, provenance
from graph_ebt_aligned.heldout import KEYS, bootstrap, inspect_records
from graph_ebt_aligned.training import load_aligned
from graph_ebt_aligned.verification import gaussian_verification


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def checkpoint(root, earlier, model, epoch):
    folder = earlier / f"mac-10ep-{model}" if epoch == 10 else root / model
    name = "last.ckpt" if epoch == 10 else f"epoch={epoch - 1}-step={epoch * 250}.ckpt"
    return folder / "checkpoints" / name


def candidate_selection(root, epochs, model, rule):
    key = "f1" if rule == "max_f1" else "recall"
    possible = (
        (epoch, row)
        for epoch in epochs
        for row in read(root / f"epoch-{epoch}" / "calibration_thresholds.csv")
        if row["model"] == model and row["rule"] == rule
    )
    return max(possible, key=lambda x: (float(x[1][key]), -x[0], -int(x[1]["step"])))


def trace_summary(path, model):
    epochs = {}
    with path.open() as handle:
        for line in tqdm(handle, desc=f"Training traces {model}", unit="batch"):
            row = json.loads(line)
            epoch = row["epoch"] + 1
            acc = epochs.setdefault(
                epoch,
                dict(
                    model=model,
                    epoch=epoch,
                    start_step=row["batch"],
                    visits=0,
                    replay_hits=0,
                    replay_attempts=0,
                    updates=0,
                    higher_order=0,
                    batches=0,
                    steps_2=0,
                    steps_3=0,
                    steps_4=0,
                    noise_sum=0.0,
                    noise_count=0,
                    alpha_count=0,
                    alpha_sum=0.0,
                    alpha_lo=float("inf"),
                    alpha_hi=0.0,
                    base_lo=float("inf"),
                    base_hi=0.0,
                    energy_update=0.0,
                    actual_update=0.0,
                    replay_age_sum=0,
                ),
            )
            acc["end_step"] = row["batch"] + 1
            steps = row["refinement"]
            acc["batches"] += 1
            acc[f"steps_{len(steps)}"] += 1
            acc["visits"] += len(row["graph_ids"])
            acc["replay_hits"] += row["replay_hits"]
            acc["replay_attempts"] += row["replay_attempts"]
            acc["replay_age_sum"] += sum(row["replay_ages"])
            acc["updates"] += len(steps)
            acc["higher_order"] += sum(s["higher_order"] for s in steps)
            for s in steps:
                alpha = s["effective_alpha"]
                base = s["base_alpha"]
                noise = s["noise_norm"]
                acc["alpha_count"] += len(alpha)
                acc["alpha_sum"] += sum(alpha)
                acc["alpha_lo"] = min(acc["alpha_lo"], min(alpha, default=float("inf")))
                acc["alpha_hi"] = max(acc["alpha_hi"], max(alpha, default=0))
                acc["base_lo"] = min(acc["base_lo"], min(base, default=float("inf")))
                acc["base_hi"] = max(acc["base_hi"], max(base, default=0))
                acc["noise_count"] += len(noise)
                acc["noise_sum"] += sum(noise)
                acc["energy_update"] += sum(s["energy_update_norm"])
                acc["actual_update"] += sum(s["actual_update_norm"])
    for row in epochs.values():
        row["effective_alpha_mean"] = row["alpha_sum"] / row["alpha_count"]
        row["noise_mean"] = row["noise_sum"] / row["noise_count"]
        row["energy_update_mean"] = row["energy_update"] / row["noise_count"]
        row["actual_update_mean"] = row["actual_update"] / row["noise_count"]
        row["replay_frequency"] = row["replay_hits"] / row["visits"]
        row["replay_age_mean"] = row["replay_age_sum"] / max(1, row["replay_hits"])
    return list(epochs.values())


def learning_curves(root, earlier):
    rows = []
    for model in ("B0", "B2"):
        for folder in (earlier / f"mac-10ep-{model}", root / model):
            files = sorted((folder / "lightning_logs").glob("version_*/metrics.csv"))
            for epoch in files:
                for r in read(epoch):
                    if any(r.get(key) for key in ("train_ce", "val_ce", "train_objective")):
                        rows.append(dict(model=model, **r))
    return rows


def milestone_differences(analysis, epochs, seed):
    """Paired evaluation differences against the 10-epoch checkpoint for each arm."""
    earlier = min(epochs)

    def indexed(epoch):
        groups = {}
        for r in read(analysis / f"epoch-{epoch}" / "graphs.csv"):
            key = r["model"], r["rule"]
            groups.setdefault(key, {})[int(r["graph"])] = [int(r[k]) for k in KEYS]
        return groups

    baseline = indexed(earlier)
    for epoch in sorted(set(epochs) - {earlier}):
        for (model, rule), rows in indexed(epoch).items():
            if model == "Direct":
                continue
            before = baseline[model, rule]
            if before.keys() != rows.keys():
                raise ValueError("Milestones use different evaluation molecules")
            ids = sorted(before)
            left, right = (np.array([table[i] for i in ids]) for table in (before, rows))
            for result in bootstrap(left, right, 5000, seed):
                yield dict(model=model, earlier=earlier, epoch=epoch, rule=rule, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--earlier", required=True, type=Path)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--ebt", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, nargs="+", default=(10, 15, 20, 30, 40, 50))
    parser.add_argument("--accelerator", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manager = DeviceManager({"accelerator": args.accelerator})
    ref = load_reference(args.ebt, manager)
    cfg = dict(ref.config["data"], num_workers=0)
    data = MolecularDataModule(cfg, args.seed)
    data.setup()
    all_records = materialize(data, "val", None, manager, None)
    _, _, _, _, ids, _ = inspect_records(all_records)
    split = read(args.split)
    for row in split:
        if ids[int(row["graph"])] != row["molecule_id"]:
            raise ValueError("Molecule fingerprint differs from the original validation split")
    eval_ids = sorted(int(r["graph"]) for r in split if r["subset"] == "evaluation")
    subset = SimpleNamespace(splits={"val": Subset(data.splits["val"], eval_ids)}, cfg=data.cfg)
    records = materialize(subset, "val", None, manager, None)
    for model in ("B0", "B2"):
        paths = (
            args.earlier / f"mac-10ep-{model}" / "trace.jsonl",
            args.root / model / "resume_trace.jsonl",
        )
        write_csv(
            args.output / f"{model}_s2_trace_summary.csv",
            [row for path in paths if path.is_file() for row in trace_summary(path, model)],
        )
    write_csv(args.output / "learning_curves.csv", learning_curves(args.root, args.earlier))
    analysis = args.analysis or args.root
    manifests = [
        json.loads((analysis / f"epoch-{epoch}" / "run.json").read_text()) for epoch in args.epochs
    ]
    if len({r["cohort_hash"] for r in manifests}) != 1:
        raise ValueError("Milestones use different validation observations")
    for path, digest in manifests[0]["checkpoints"].items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Original checkpoint changed: {path}")
    write_csv(
        args.output / "paired_change_from_epoch_10.csv",
        list(milestone_differences(analysis, args.epochs, args.seed)),
    )
    selected, aggregate, graphs = [], [], []
    for model in ("B0", "B2"):
        for rule in ("max_f1", "fp_0.05"):
            epoch, fit = candidate_selection(analysis, args.epochs, model, rule)
            chosen = checkpoint(args.root, args.earlier, model, epoch)
            threshold = float(fit["cutoff"]) if fit["cutoff"] else float("inf")
            module = manager.move(load_aligned(chosen)).eval().requires_grad_(False)
            step = int(fit["step"])
            stats, per_graph = gaussian_verification(
                records, module, threshold, args.seed + 500_000, step, False
            )
            tag = dict(model=model, epoch=epoch, step=step, rule=rule)
            selected.append(
                dict(
                    **tag,
                    cutoff=fit["cutoff"],
                    checkpoint=str(chosen),
                    calibration_recall=float(fit["recall"]),
                    calibration_f1=float(fit["f1"]),
                )
            )
            aggregate.extend(dict(**tag, **r) for r in stats)
            graphs.extend(dict(**tag, **(r | {"graph": eval_ids[r["graph"]]})) for r in per_graph)
    write_csv(args.output / "selected.csv", selected)
    write_csv(args.output / "verification.csv", aggregate)
    write_csv(args.output / "verification_graphs.csv", graphs)
    meta = SimpleNamespace(ebt=args.ebt, direct=None, aligned=None, control_aligned=None)
    config = cfg | {"run": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    write_json(
        args.output / "run.json",
        provenance(meta, manager, config)
        | dict(
            split=str(args.split),
            analysis=str(args.analysis or args.root),
            epochs=args.epochs,
            selected=selected,
            seed=args.seed,
        ),
    )


if __name__ == "__main__":
    main()
