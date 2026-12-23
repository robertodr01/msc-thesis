"""Produce a notebook and seed-level summaries from the fixed confirmation study."""

import csv
import json
import statistics
import sys
from pathlib import Path


def main():
    directory = Path(sys.argv[1])
    seeds = (42, 43, 44)
    metrics = ("errors", "excess_errors", "recall", "false_bonds", "f1", "exact")
    selected = []
    for seed in seeds:
        with (directory / f"seed-{seed}" / "selected.csv").open() as handle:
            selected.extend(dict(seed=seed, **r) for r in csv.DictReader(handle))
        with (directory / f"seed-{seed}" / "ranking.csv").open() as handle:
            selected.extend(
                dict(seed=seed, rule=f"ranking_step_{r['step']}", **r)
                for r in csv.DictReader(handle)
                if r["step"] in {"3", "32"}
            )
    fields = ("cohort", "model", "rule", "metric", "mean", "sample_sd", "n_seeds")
    with (directory / "seed_summary.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for cohort, members in (("replication", (43, 44)), ("all", seeds)):
            for name in ("E0", "E2", "E2-E0"):
                for rule in sorted({r["rule"] for r in selected}):
                    reported = (
                        ("ap", "mrr", "hits_at_1", "oracle_recall_at_k", "ce")
                        if rule.startswith("ranking_")
                        else metrics
                    )
                    for metric in reported:
                        values = {
                            (r["model"], r["seed"]): float(r[metric])
                            for r in selected
                            if r["rule"] == rule
                        }
                        sample = [
                            values[("E2", s)] - values[("E0", s)]
                            if name == "E2-E0"
                            else values[(name, s)]
                            for s in members
                        ]
                        writer.writerow(
                            dict(
                                cohort=cohort,
                                model=name,
                                rule=rule,
                                metric=metric,
                                mean=statistics.mean(sample),
                                sample_sd=statistics.stdev(sample),
                                n_seeds=len(sample),
                            )
                        )
    source = Path("src/graph-ebt-edge-aware/notebooks/edge_aware_ebt_analysis.ipynb")
    notebook = json.loads(source.read_text())
    notebook["cells"].append(
        dict(
            cell_type="markdown",
            metadata={},
            source=[
                "## Seed confirmation\n",
                "Report seeds 43 and 44 separately from the exploratory seed 42.\n",
            ],
        )
    )
    code = f"""confirmation = Path({str(directory.resolve())!r})
for seed in (42, 43, 44):
    path = confirmation / f"seed-{{seed}}"
    with (path / "selected.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["rule"] in {{"min_errors", "fp_0.05"}}:
            print(seed, row["model"], row["rule"], row["errors"], row["false_bonds"], row["recall"])
    with (path / "paired_bootstrap.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["metric"] == "errors" and row["rule"] == "min_errors":
                print(seed, row["comparison"], row["difference"], row["lower"], row["upper"])
with (confirmation / "seed_summary.csv").open() as handle:
    for row in csv.DictReader(handle):
        if row["rule"] == "min_errors" and row["metric"] == "errors":
            print(row)
"""
    notebook["cells"].append(
        dict(
            cell_type="code",
            metadata={},
            execution_count=None,
            outputs=[],
            source=code.splitlines(keepends=True),
        )
    )
    (directory / "seed_confirmation_analysis.ipynb").write_text(
        json.dumps(notebook, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
