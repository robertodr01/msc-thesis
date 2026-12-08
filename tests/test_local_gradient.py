from types import SimpleNamespace

import pytest
import torch

from graph_energy.local_gradient import descent_signals
from graph_energy.refinement import existence_logits


@pytest.mark.parametrize("categorical", [False, True])
def test_existence_direction_matches_finite_difference(categorical):
    module = SimpleNamespace(
        categorical=categorical, binary_scores=existence_logits if categorical else lambda z: z
    )
    z = torch.tensor([[[1.0, -2.0, 3.0], [2.0, 3.0, -1.0]]], dtype=torch.float64)
    gradient = torch.tensor([[[0.5, 0.3, 0.2], [-0.5, 0.3, 0.2]]], dtype=torch.float64)
    if not categorical:
        z, gradient = z[..., 0], gradient[..., 0]
    epsilon = 1e-5
    slope, change, p = descent_signals(module, z, gradient, epsilon)
    central = (
        module.binary_scores(z - epsilon * gradient) - module.binary_scores(z + epsilon * gradient)
    ) / (2 * epsilon)
    torch.testing.assert_close(slope, central)
    torch.testing.assert_close(change / epsilon, slope, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(p, module.binary_scores(z).sigmoid())
