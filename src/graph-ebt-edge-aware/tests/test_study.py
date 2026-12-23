"""Paired treatment effects use molecule identity rather than row order."""

from graph_ebt_edge_aware.study import paired_intervals


def test_paired_bootstrap_matches_molecule_ids():
    rows = []
    for model, observations in (("E0", [(4, 1), (2, 1)]), ("E2", [(2, 0), (4, 0)])):
        rows.extend(
            dict(
                model=model,
                ablation="native",
                rule="min_errors",
                graph=graph,
                positive=1,
                correct=1 - error,
                wrong=0,
                false=0,
                errors=error,
                exact=1 - error,
                connectivity_exact=1 - error,
            )
            for graph, error in observations
        )
    intervals = list(paired_intervals(rows, 42))
    match = next(r for r in intervals if r["comparison"] == "E2-E0" and r["metric"] == "errors")
    assert match["difference"] == match["lower"] == match["upper"] == -1
