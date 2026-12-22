"""Regression tests for calibration separation and graph error accounting."""

import numpy as np
from graph_ebt_aligned.heldout import analyze_model, bootstrap, evaluate_pairs, stratified_halves
from graph_ebt_aligned.sparse import threshold_sweep


def test_stratified_halves_are_disjoint_and_balanced():
    nodes = np.array([4, 4, 4, 5, 5, 6, 6, 6])
    missing = np.array([1, 1, 1, 2, 2, 1, 2, 2])
    cal, evaluation = stratified_halves(nodes, missing, 42)
    assert len(cal) == len(evaluation) == 4
    assert np.intersect1d(cal, evaluation).size == 0
    np.testing.assert_array_equal(np.sort(np.r_[cal, evaluation]), np.arange(8))
    for group in {(n, k) for n, k in zip(nodes, missing, strict=True)}:
        take = (nodes == group[0]) & (missing == group[1])
        assert abs(take[cal].sum() - take[evaluation].sum()) <= 1


def test_threshold_and_step_choices_ignore_evaluation_labels():
    z = np.random.default_rng(42).normal(size=(6, 4, 5))
    target = np.tile([0, 0, 2, 4], (len(z), 1))
    mask = np.ones(target.shape, dtype=bool)
    cal, evaluation = np.arange(3), np.arange(3, 6)
    stages = {0: z, 1: z / 2}
    fits, *_, steps = analyze_model("test", stages, target, mask, cal, evaluation, 0.0)
    target[evaluation] = [1, 2, 3, 0]
    changed, *_, later_steps = analyze_model("test", stages, target, mask, cal, evaluation, 0.0)
    assert fits == changed and steps == later_steps


def test_false_positive_budget_and_error_accounting():
    logits = np.array([[[0.0, 4, 0, 0, 0], [1, 0, 2, 0, 0], [0, 0, 0, 0, 0]]])
    target = np.array([[1, 3, 0]])
    mask = np.ones(target.shape, dtype=bool)
    fits, _ = threshold_sweep(logits, target, mask, 0.0, fp_budgets=(0.1, 1.0))
    allowed = {r["rule"]: r for r in fits}
    assert allowed["fp_0.1"]["false_bonds"] == 0
    assert allowed["fp_1"]["recall"] == 1
    decoded, _, _ = evaluate_pairs(logits, target, mask, 0)
    baseline, _, _ = evaluate_pairs(logits, target, mask, None)
    assert decoded[0, :5].tolist() == [2, 1, 1, 1, 2]
    assert baseline[0, :5].tolist() == [2, 0, 0, 0, 2]
    assert all(r["lower"] == r["upper"] == 0 for r in bootstrap(decoded, decoded, 10, 42))
