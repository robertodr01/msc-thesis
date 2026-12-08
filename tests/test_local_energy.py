import pytest

from graph_energy.local_energy import matched_summary


def test_matched_summary_distinguishes_preference_from_descent():
    result = matched_summary(
        {
            (0, 1): ([1.0], [2.0, 3.0]),
            (1, 1): ([-1.0], [1.0]),
            (1, 2): ([-3.0], [-3.0]),
            (2, 1): ([1.0], []),
        },
        tolerance=1e-5,
    )
    assert result["graphs"] == 2
    assert result["matched_ranking"] == pytest.approx(0.875)
    assert result["true_decreases"] == pytest.approx(0.5)
    assert result["false_decreases"] == pytest.approx(0.25)
    assert result["true_minus_false"] == pytest.approx(-1.25)
