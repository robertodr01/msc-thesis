"""Diagnostics use the update coordinate and preserve the original trajectory."""

import numpy as np
from graph_ebt_aligned.landscape import landscape_rows
from scipy.special import softmax


def test_reconstruct_post_softmax_step_and_cosine():
    z = np.array([[[0.2, 0.1, -0.5, 0.0, 0.3], [0.3, 0.0, 0.1, 0.4, -0.2]]])
    p = softmax(z, axis=-1)
    target = np.array([[1, 0]])
    mask = np.array([[True, True]])
    gp = softmax(p, axis=-1) - np.eye(5)[target]
    alpha = np.array([1.5])
    gain = np.ones(5)
    raw = p - 1.5 * gp
    next_z = raw / np.sqrt((raw**2).mean(-1, keepdims=True) + np.finfo(raw.dtype).eps)
    snapshots = {
        0: (z, np.zeros_like(z), gp, next_z - z),
        1: (next_z, np.zeros_like(z), gp, np.zeros_like(z)),
    }
    rows = landscape_rows(
        snapshots,
        target,
        mask,
        "official_ebt_gradient",
        np.array([0]),
        0.5,
        scales={0: alpha, 1: alpha},
        gain=gain,
    )
    np.testing.assert_allclose(rows[0]["ce_cosine"], 1)
    np.testing.assert_allclose(rows[0]["balanced_ce_cosine"], 1)
    np.testing.assert_allclose(rows[0]["replayed_update_linf"], 0, atol=1e-14)
    assert rows[-1]["update_norm"] is None
