"""Supervise the negative energy gradient in packed binary logit space."""

from dataclasses import dataclass
from math import isfinite

import torch

STATES = {"initial", "interpolated", "target", "on_policy", "perturbed"}


@dataclass(frozen=True)
class MatchingConfig:
    gradient_matching_mode: str = "none"
    lambda_ebt: float = 1.0
    lambda_gm: float = 0.0
    target_logit_magnitude: float = 4.0
    matching_reduction: str = "class_balanced"
    state_sampling: tuple = ("initial", "interpolated")
    perturb_std: float = 0.25
    warmup_epochs: int = 0
    freeze_prior: bool = True

    def __post_init__(self):
        if self.gradient_matching_mode not in ("none", "transport", "residual"):
            raise ValueError("Invalid gradient_matching_mode")
        if self.matching_reduction not in ("standard", "class_balanced"):
            raise ValueError("Invalid matching_reduction")
        if not self.state_sampling or set(self.state_sampling) - STATES:
            raise ValueError("Invalid state_sampling")
        if self.gradient_matching_mode == "transport" and "target" in self.state_sampling:
            raise ValueError("Constant transport on the target would push beyond it")
        values = (self.lambda_ebt, self.lambda_gm, self.target_logit_magnitude, self.perturb_std)
        if any(not isfinite(v) or v < 0 for v in values) or not self.target_logit_magnitude:
            raise ValueError("Invalid loss weights, target magnitude or noise")
        if self.lambda_gm and self.gradient_matching_mode == "none":
            raise ValueError("Specify a matching mode when lambda_gm is nonzero")
        if not self.lambda_ebt and not self.lambda_gm:
            raise ValueError("At least one objective must have positive weight")
        if self.warmup_epochs < 0 or (self.warmup_epochs and not self.lambda_gm):
            raise ValueError("Warm-up requires active matching")
        if not self.freeze_prior:
            raise ValueError("The baseline has a fixed Gaussian initializer and no trainable prior")


def interpolate(initial, target, time):
    return torch.lerp(initial, target, time)


def field_target(mode, initial, target, state):
    if mode == "transport":
        return target - initial
    if mode == "residual":
        return target - state
    raise ValueError("Matching requires a transport or residual field")


def masked_mse(predicted, desired, mask, labels, reduction):
    squared = (predicted - desired).square()
    if reduction == "standard":
        groups = [mask]
    elif reduction == "class_balanced":
        groups = [mask & labels.bool(), mask & ~labels.bool()]
    else:
        raise ValueError("Unknown MSE reduction")
    counts = torch.stack([group.sum(1) for group in groups])
    sums = torch.stack([squared.masked_fill(~group, 0).sum(1) for group in groups])
    present = counts > 0
    per_graph = (sums / counts.clamp_min(1)).sum(0) / present.sum(0).clamp_min(1)
    return per_graph.sum() / mask.any(1).sum().clamp_min(1)


def sampled_states(initial, target, mask, states, generator, perturb_std, on_policy):
    """Sample each requested source once; a uniform t is shared by a graph's pairs."""
    for name in states:
        if name == "initial":
            state = initial
        elif name == "target":
            state = target
        elif name == "on_policy":
            state = on_policy
        else:
            t = torch.rand((len(initial), 1), generator=generator, dtype=initial.dtype)
            state = interpolate(initial, target, t.to(initial.device))
            if name == "perturbed":
                noise = torch.randn(initial.shape, generator=generator, dtype=initial.dtype)
                state = state + perturb_std * noise.to(initial.device)
        yield state.detach().masked_fill(~mask, 0)
