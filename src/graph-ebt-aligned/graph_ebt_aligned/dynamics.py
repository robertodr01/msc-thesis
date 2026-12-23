"""Refinement in logit or post-softmax coordinates."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from math import isfinite

import torch
from graph_ebt_rwpe.data import BOND_CLASSES, prediction_mask
from graph_ebt_rwpe.refinement import Candidate

from graph_ebt_aligned.objectives import group_weights


@dataclass(frozen=True)
class Dynamics:
    mode: str = "logit_gradient"
    alpha: float = 1.0
    steps: int = 3
    random_steps: tuple[int, int] | None = None
    alpha_factor: float = 1.0
    learn_alpha: bool = False
    alpha_lr_multiplier: float = 1.5
    noise_train: float = 0.0
    noise_eval: float = 0.0
    first_noise_only: bool = False
    detach_state: bool = False
    truncate: bool = False
    supervision: str = "final"
    norm_state: bool = False
    energy_temperature: float = 0.0
    replay_probability: float = 0.0
    replay_capacity: int = 192
    initial: str = "gaussian"
    alpha_scope: str = "graph"

    def __post_init__(self):
        if self.alpha_scope not in {"graph", "pair"}:
            raise ValueError("Invalid energy modulation scope")
        if self.mode not in {"logit_gradient", "official_ebt_gradient"}:
            raise ValueError(f"Unknown gradient coordinate {self.mode}")
        if self.initial not in {"gaussian", "official", "warm", "marginal"}:
            raise ValueError(f"Unknown initialization {self.initial}")
        if self.supervision not in {"mean", "final"}:
            raise ValueError("Supervision must be mean or final")
        if self.random_steps and not 1 <= self.random_steps[0] <= self.random_steps[1]:
            raise ValueError("Invalid training step interval")
        if self.steps < 0 or self.alpha <= 0 or self.alpha_factor < 1:
            raise ValueError("Invalid refinement step count or alpha")
        for value in (
            self.alpha,
            self.alpha_factor,
            self.noise_train,
            self.noise_eval,
            self.energy_temperature,
            self.alpha_lr_multiplier,
        ):
            if not isfinite(value) or value < 0:
                raise ValueError("Expected finite nonnegative dynamics parameters")
        if not 0 <= self.replay_probability <= 1 or self.replay_capacity < 1:
            raise ValueError("Invalid replay probability or capacity")


PROFILES = {
    "A0": Dynamics(),
    "A1": Dynamics(mode="official_ebt_gradient"),
    "A2": Dynamics(alpha=0.5),
    "A3": Dynamics(random_steps=(2, 3)),
    "A4": Dynamics(replay_probability=0.5),
    "A5": Dynamics(noise_train=3.0),
    "A6": Dynamics(
        mode="official_ebt_gradient",
        alpha=0.5,
        steps=4,
        random_steps=(2, 4),
        alpha_factor=2.0,
        noise_train=3.0,
        noise_eval=3.0,
        truncate=True,
        norm_state=True,
        energy_temperature=9.0,
        replay_probability=0.5,
        initial="official",
    ),
    "A7": Dynamics(initial="marginal"),
}
# The marginal prior is a single change relative to the S2 adaptation.
PROFILES["A7"] = replace(PROFILES["A6"], initial="marginal")


# Cumulative graph ablations. The full profile follows the checked-in NLP S2 shell script.
S2_PROFILES = {"A0": Dynamics()}
for name, changes in (
    ("A1", {"alpha_factor": 2.0}),
    ("A2", {"random_steps": (2, 4)}),
    ("A3", {"noise_train": 3.0, "noise_eval": 3.0}),
    ("A4", {"replay_probability": 0.5, "replay_capacity": 32768}),
    ("A5", {"truncate": True, "norm_state": True, "energy_temperature": 9.0}),
    ("A6", {"mode": "official_ebt_gradient"}),
):
    S2_PROFILES[name] = replace(list(S2_PROFILES.values())[-1], **changes)


def draw(shape, rng, reference, *, normal=True):
    factory = torch.randn if normal else torch.rand
    return factory(shape, generator=rng, dtype=reference.dtype, device="cpu").to(reference.device)


def initialize(candidate, rng, *, method, std=1.0, marginal=None, warm=None):
    if method == "warm":
        if warm is None:
            raise ValueError("Warm start requires a frozen proposer")
        z = warm
    elif method in {"gaussian", "official", "marginal"}:
        z = candidate.initialize(std, rng)
        if method == "marginal":
            if marginal is None:
                raise ValueError("The marginal prior must be fit on training observations")
            z = z + marginal.to(z).log()
    else:
        raise ValueError(f"Unknown initialization {method}")
    return z.masked_fill(~candidate.mask[..., None], 0).detach()


def train_marginal(dataset):
    """Fit on the same eligible unknown pairs used by the training objective."""
    counts = torch.ones(BOND_CLASSES, dtype=torch.float64)
    for index in range(len(dataset)):
        item = dataset[index]
        mask = prediction_mask(item["context"], item["nodes"])
        counts += item["target"][mask].bincount(minlength=BOND_CLASSES)
    return (counts / counts.sum()).float(), counts


class TypedCandidate(Candidate):
    def from_probabilities(self, p):
        observed = torch.nn.functional.one_hot(self.context, BOND_CLASSES).to(p)
        dense = torch.where(self.unknown[..., None], p[:, self.index], observed)
        return dense * self.valid[..., None]


@dataclass
class State:
    logits: torch.Tensor
    energy: torch.Tensor
    grad_logit: torch.Tensor
    grad_probability: torch.Tensor
    update: torch.Tensor
    noise: torch.Tensor


@torch.enable_grad()
def refine(
    model,
    inputs,
    initial,
    spec,
    *,
    rng,
    training=False,
    alpha=None,
    norm=None,
    diagnostics=False,
    capture=None,
    oracle_target=None,
    oracle_positive_weight=None,
    update_stats=None,
    trace=None,
):
    """Oracle targets are allowed solely in the explicitly diagnostic path."""
    if oracle_target is not None and (training or spec.mode != "logit_gradient"):
        raise ValueError("The oracle is an evaluation-only logit CE control")
    if oracle_positive_weight is not None and oracle_target is None:
        raise ValueError("Balanced oracle requires diagnostic targets")
    x, context, nodes = inputs
    candidate = TypedCandidate(context, nodes)
    mask = candidate.mask[..., None]
    z = initial.detach()
    steps = spec.steps
    if training and spec.random_steps:
        lo, hi = spec.random_steps
        steps = int(torch.randint(lo, hi + 1, (), generator=rng))
    alpha = z.new_tensor(spec.alpha) if alpha is None else alpha
    alpha = alpha.clamp_min(0.0001)
    if training and spec.alpha_factor > 1:
        factor = spec.alpha_factor
        alpha = alpha * (
            1 / factor + (factor - 1 / factor) * draw((*z.shape[:2], 1), rng, z, normal=False)
        )
    std = spec.noise_train if training else spec.noise_eval
    states, post = {}, []
    # Record the realized update on its outgoing state; the final state has no update.
    for step in range(steps + 1):
        record = diagnostics and (capture is None or step in capture)
        if step == steps and not record:
            break
        if not training or spec.detach_state:
            z = z.detach()
        z = z.requires_grad_(True)
        noise = torch.zeros_like(z)
        if step < steps and std and (not spec.first_noise_only or step == 0):
            noise = std * draw(z.shape, rng, z) * mask
        latent = z + noise if step < steps and std else z
        p = latent.softmax(-1)
        dense = candidate.from_probabilities(p)
        if spec.alpha_scope == "pair" and spec.energy_temperature:
            energy, pair_energy = model.energy_terms(x, context, dense, nodes)
        else:
            energy = model(x, context, dense, nodes)
        higher = training and (not spec.truncate or step == steps - 1)
        if record:
            gp, gz = torch.autograd.grad(energy.sum(), (p, latent), create_graph=higher)
        elif spec.mode == "logit_gradient":
            (gz,) = torch.autograd.grad(energy.sum(), latent, create_graph=higher)
        else:
            (gp,) = torch.autograd.grad(energy.sum(), p, create_graph=higher)
        update = torch.zeros_like(z)
        if step < steps:
            scaled = alpha
            if spec.energy_temperature:
                if spec.alpha_scope == "pair":
                    local = pair_energy[:, candidate.i, candidate.j, None]
                    scaled = (
                        alpha
                        * ((local if higher else local.detach()) / spec.energy_temperature).exp()
                    )
                else:
                    per_pair = energy / (nodes.sum(-1) * (nodes.sum(-1) - 1) / 2).clamp_min(1)
                    if not higher:
                        per_pair = per_pair.detach()
                    scaled = (
                        alpha
                        * (per_pair / spec.energy_temperature).clamp(-10, 10).exp()[:, None, None]
                    )
            if oracle_target is not None:
                # CE over each molecule's valid unknown pairs, independently across the batch.
                target = torch.nn.functional.one_hot(oracle_target, z.shape[-1]).to(z)
                if oracle_positive_weight is None:
                    gradient = (p - target) * mask / mask.sum(1, keepdim=True).clamp_min(1)
                else:
                    positive = mask & (oracle_target[..., None] > 0)
                    weights = group_weights(
                        positive, mask & ~positive, p.new_tensor(oracle_positive_weight), dim=1
                    )
                    gradient = (p - target) * weights.to(p)
                origin = z
            elif spec.mode == "logit_gradient":
                origin, gradient = latent, gz
            else:
                origin, gradient = p, gp
            descent = scaled * gradient
            next_z = origin - descent
            if norm is not None:
                next_z = norm(next_z)
            next_z = torch.where(mask, next_z, z)
            update = next_z - z
            post.append(next_z)
            if trace is not None:
                trace.append(
                    {
                        "step": step,
                        "higher_order": higher,
                        "base_alpha": alpha.detach().expand_as(mask)[mask].cpu().tolist(),
                        "effective_alpha": scaled.detach().expand_as(mask)[mask].cpu().tolist(),
                        "energy_update_norm": (descent.detach() * mask)
                        .flatten(1)
                        .norm(dim=1)
                        .cpu()
                        .tolist(),
                        "noise_norm": noise.detach().flatten(1).norm(dim=1).cpu().tolist(),
                        "actual_update_norm": update.detach().flatten(1).norm(dim=1).cpu().tolist(),
                    }
                )
            if update_stats is not None:
                update_stats.append(
                    (
                        noise.detach().flatten(1).norm(dim=1).mean(),
                        update.detach().flatten(1).norm(dim=1).mean(),
                    )
                )
        if record:
            # Gradients refer to the point after noise. Energy compares unperturbed states.
            if std and step < steps:
                with torch.no_grad():
                    energy = model(x, context, candidate.from_probabilities(z.softmax(-1)), nodes)
            states[step] = State(*(t.detach() for t in (z, energy, gz, gp, update, noise)))
        if step < steps:
            z = next_z
    return post, states


class Replay:
    """A train-local FIFO with detached CPU states and no labels."""

    def __init__(self, capacity):
        self.items = OrderedDict()
        self.capacity = capacity
        self.clock = 0
        self.inserted = {}
        self.last_ages = []
        self.last_positions = []
        self.attempts = 0

    def state_dict(self):
        return dict(items=self.items, inserted=self.inserted, clock=self.clock)

    def load_state_dict(self, state):
        self.items = OrderedDict((key, value.cpu()) for key, value in state["items"].items())
        self.inserted = state["inserted"]
        self.clock = state["clock"]

    @staticmethod
    def keys(ids, inputs, mask):
        tensors = [t.detach().cpu().contiguous().numpy() for t in (*inputs, mask)]
        return [(int(index), *(a[i].tobytes() for a in tensors)) for i, index in enumerate(ids)]

    def mix(self, keys, fresh, chance, rng):
        chosen = torch.rand(len(keys), generator=rng) < chance
        hits = 0
        self.attempts = int(chosen.sum())
        self.last_ages = []
        self.last_positions = []
        z = fresh.clone()
        for i, key in enumerate(keys):
            if chosen[i] and key in self.items:
                z[i] = self.items[key].to(z)
                hits += 1
                self.last_ages.append(self.clock - self.inserted[key])
                self.last_positions.append(i)
        return z, hits

    def add(self, keys, final):
        self.clock += 1
        for key, state in zip(keys, final.detach().cpu(), strict=True):
            self.items[key] = state.clone()
            self.inserted[key] = self.clock
            self.items.move_to_end(key)
            if len(self.items) > self.capacity:
                old, _ = self.items.popitem(last=False)
                del self.inserted[old]
