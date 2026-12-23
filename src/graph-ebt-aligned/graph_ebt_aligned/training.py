"""Matched training and fixed-corruption overfit routines."""

import json
from dataclasses import asdict
from math import cos, pi

import lightning.pytorch as pl
import torch
from graph_ebt_rwpe.data import BOND_CLASSES
from graph_ebt_rwpe.experiment import model_inputs, write_csv
from graph_ebt_rwpe.models.transformer import GraphEnergyTransformer
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm

from graph_ebt_aligned.dynamics import Dynamics, Replay, TypedCandidate, initialize, refine
from graph_ebt_aligned.objectives import typed_loss


class Indexed(Dataset):
    def __init__(self, dataset, *, fixed=False):
        self.dataset = dataset
        self.fixed = fixed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if self.fixed:
            # LinkDataset uses the epoch to generate train-corruption seeds.
            self.dataset.epoch = 0
        return dict(self.dataset[index], graph_id=index)


class AlignedModel(pl.LightningModule):
    def __init__(self, model, spec, seed, training, marginal=None, proposer=None, provenance=None):
        super().__init__()
        self.save_hyperparameters(
            {
                "model": model,
                "spec": asdict(spec),
                "seed": seed,
                "training": training,
                "provenance": provenance,
            }
        )
        model_options = dict(model)
        if model_options.pop("backbone", "legacy") == "edge":
            from graph_ebt_edge_aware.model import EdgeEnergy

            self.network = EdgeEnergy(**model_options)
        else:
            self.network = GraphEnergyTransformer(**model_options, edge_dim=2 * BOND_CLASSES - 1)
        self.spec = spec
        self.seed = seed
        self.optimization = training
        self.proposer = proposer
        if proposer is not None:
            proposer.eval().requires_grad_(False)
        self.register_buffer("marginal", marginal)
        self.alpha = nn.Parameter(torch.tensor(spec.alpha), requires_grad=spec.learn_alpha)
        self.norm = nn.RMSNorm(BOND_CLASSES) if spec.norm_state else None
        self.replay = Replay(spec.replay_capacity)
        self.train_rng = torch.Generator().manual_seed(seed + 3)
        self.trace_path = None
        self.replay_rng = (
            torch.Generator().manual_seed(seed + 13)
            if training.get("separate_replay_rng")
            else None
        )
        self.val_rng = torch.Generator().manual_seed(seed + 1)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["aligned_train_rng"] = self.train_rng.get_state()
        checkpoint["aligned_replay"] = self.replay.state_dict()
        if self.replay_rng is not None:
            checkpoint["aligned_replay_rng"] = self.replay_rng.get_state()

    def on_load_checkpoint(self, checkpoint):
        if "aligned_train_rng" in checkpoint:
            self.train_rng.set_state(checkpoint["aligned_train_rng"].cpu())
            self.replay.load_state_dict(checkpoint["aligned_replay"])
        if self.replay_rng is not None and "aligned_replay_rng" in checkpoint:
            self.replay_rng.set_state(checkpoint["aligned_replay_rng"].cpu())

    def on_validation_epoch_start(self):
        self.val_rng.manual_seed(self.seed + 1)

    def objective(self, batch, training):
        inputs = tuple(batch[k] for k in ("x", "context", "nodes"))
        candidate = TypedCandidate(*inputs[1:])
        rng = self.train_rng if training else self.val_rng
        warm = None
        if self.spec.initial == "warm":
            with torch.no_grad():
                self.proposer.eval()
                warm = self.proposer.predict_edges(*inputs)
        initial = initialize(
            candidate,
            rng,
            method=self.spec.initial,
            std=self.optimization["init_std"],
            marginal=self.marginal,
            warm=warm,
        )
        hits = 0
        use_replay = training and self.spec.replay_probability > 0
        if use_replay:
            keys = self.replay.keys(batch["graph_id"], inputs, candidate.mask)
            initial, hits = self.replay.mix(
                keys, initial, self.spec.replay_probability, self.replay_rng or rng
            )
        updates = []
        trace = [] if training and self.trace_path else None
        post, _ = refine(
            self.network,
            inputs,
            initial,
            self.spec,
            rng=rng,
            training=training,
            alpha=self.alpha,
            norm=self.norm,
            update_stats=updates if training else None,
            trace=trace,
        )
        if use_replay:
            self.replay.add(keys, post[-1])
        if trace is not None:
            row = dict(
                epoch=self.current_epoch,
                batch=self.global_step,
                graph_ids=batch["graph_id"].cpu().tolist(),
                unknown_pairs=candidate.mask.sum(1).cpu().tolist(),
                replay_attempts=self.replay.attempts,
                replay_hits=hits,
                replay_ages=self.replay.last_ages,
                refinement=trace,
            )
            if self.replay_rng is not None:
                p = initial.softmax(-1)
                eligible = candidate.mask
                denominator = eligible.sum(1).clamp_min(1)
                positions = self.replay.last_positions
                density = ((1 - p[..., 0]) * eligible).sum(1) / denominator
                entropy = -(p * initial.log_softmax(-1)).sum(-1)
                entropy = (entropy * eligible).sum(1) / denominator
                row.update(
                    replay_positions=positions,
                    initial_density=density.cpu().tolist(),
                    initial_entropy=entropy.cpu().tolist(),
                )
            with self.trace_path.open("a") as out:
                out.write(json.dumps(row) + "\n")
        target = batch["target"][:, candidate.i, candidate.j]
        mask = candidate.mask

        final = typed_loss(post[-1], target, mask)
        mode = self.optimization.get("loss", "ce")
        if mode == "ce" and self.spec.supervision == "final":
            loss = final
        else:
            states = post if self.spec.supervision == "mean" else post[-1:]
            loss = torch.stack(
                [
                    typed_loss(
                        z,
                        target,
                        mask,
                        mode=mode,
                        weight=self.optimization.get("positive_weight", 0.5),
                        beta=self.optimization.get("type_weight", 1.0),
                    )
                    for z in states
                ]
            ).mean()
        return loss, final, len(post), hits, updates

    def training_step(self, batch, batch_idx):
        loss, final, steps, hits, updates = self.objective(batch, True)
        size = len(batch["x"])
        self.log("train_ce", final, prog_bar=True, on_epoch=True, on_step=False, batch_size=size)
        if self.optimization.get("loss", "ce") != "ce":
            self.log("train_objective", loss, on_epoch=True, on_step=False, batch_size=size)
        self.log("train_steps", float(steps), on_epoch=True, on_step=True, batch_size=size)
        self.log("replay_hits", float(hits), on_epoch=True, on_step=True, batch_size=size)
        self.log("alpha", self.alpha.detach(), on_epoch=True, on_step=False, batch_size=size)
        for key, values in zip(
            ("train_noise_norm", "train_update_norm"), zip(*updates, strict=True), strict=True
        ):
            self.log(key, torch.stack(values).mean(), on_epoch=True, on_step=True, batch_size=size)
        return loss

    def on_before_optimizer_step(self, optimizer):
        if self.trace_path:
            gradients = [p.grad.detach() for p in self.network.parameters() if p.grad is not None]
            norm = torch.stack([g.norm() for g in gradients]).norm()
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite energy-network parameter gradient")
            self.log("energy_network_gradient_norm", norm, on_step=True, on_epoch=True)

    def validation_step(self, batch, batch_idx):
        _, final, _, _, _ = self.objective(batch, False)
        self.log("val_ce", final, prog_bar=True, batch_size=len(batch["x"]))

    def configure_optimizers(self):
        base = self.optimization["learning_rate"]
        groups = [
            dict(
                params=list(self.network.parameters())
                + (list(self.norm.parameters()) if self.norm is not None else [])
            )
        ]
        if self.spec.learn_alpha:
            groups.append(
                dict(params=[self.alpha], lr=base * self.spec.alpha_lr_multiplier, weight_decay=0.0)
            )
        optimizer = torch.optim.AdamW(
            groups, lr=base, weight_decay=self.optimization["weight_decay"]
        )
        warmup = self.optimization.get("warmup_steps")
        if warmup is None:
            return optimizer
        total = self.trainer.estimated_stepping_batches

        def schedule(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return 0.1 + 0.9 * (1 + cos(pi * progress)) / 2

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, schedule),
                "interval": "step",
            },
        }


def read_aligned_checkpoint(path):
    """Load tensor checkpoints, including older manifests containing TorchVersion."""
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)


def load_aligned(path, proposer=None):
    state = read_aligned_checkpoint(path)
    h = state["hyper_parameters"]
    parameters = state["state_dict"]
    if h["spec"]["initial"] != "warm":
        proposer = None
    elif proposer is None:
        raise ValueError("This checkpoint requires its frozen warm-start proposer")
    module = AlignedModel(
        **(h | {"spec": Dynamics(**h["spec"])}),
        marginal=parameters.get("marginal"),
        proposer=proposer,
    )
    module.load_state_dict(parameters)
    return module


def overfit(module, dataset, manager, output, iterations):
    """Fixed corruption and fixed candidate noise for 32-64 train molecules."""
    model = manager.move(module).train()
    batch = next(
        iter(
            DataLoader(
                Subset(Indexed(dataset, fixed=True), range(min(40, len(dataset)))), batch_size=40
            )
        )
    )
    batch = manager.move(batch)
    inputs = model_inputs(batch, manager)
    candidate = TypedCandidate(*inputs[1:])
    target = batch["target"][:, candidate.i, candidate.j]
    mask = candidate.mask
    rng = torch.Generator().manual_seed(model.seed + 3)
    with torch.no_grad():
        warm = model.proposer.eval().predict_edges(*inputs) if model.proposer is not None else None
    initial = initialize(
        candidate,
        rng,
        method=model.spec.initial,
        std=model.optimization["init_std"],
        marginal=model.marginal,
        warm=warm,
    )
    opt = model.configure_optimizers()
    rows = []
    for index in tqdm(range(iterations + 1), desc="Fixed batch"):
        rng.manual_seed(model.seed + 4)
        opt.zero_grad()
        post, _ = refine(
            model.network,
            inputs,
            initial,
            model.spec,
            rng=rng,
            training=True,
            alpha=model.alpha,
            norm=model.norm,
        )
        z = post[-1][mask]
        loss = F.cross_entropy(z, target[mask])
        prediction = post[-1].argmax(-1)
        match = (prediction == target) | ~mask
        missing = mask & (target > 0)
        rows.append(
            dict(
                iteration=index,
                ce=float(loss.detach()),
                pair_accuracy=float(match[mask].float().mean()),
                exact_match=float(match.all(-1).float().mean()),
                typed_positive_recall=float(match[missing].float().mean()),
                presence_recall=float((prediction[missing] > 0).float().mean()),
                no_bond_baseline=float((target[mask] == 0).float().mean()),
            )
        )
        if index < iterations:
            loss.backward()
            opt.step()
    write_csv(output / "overfit.csv", rows)
    per_graph = []
    for index in range(len(target)):
        errors = mask[index] & (prediction[index] != target[index])
        per_graph.append(
            dict(
                graph=index,
                unknown_pairs=int(mask[index].sum()),
                errors=int(errors.sum()),
                exact_match=bool(match[index].all()),
            )
        )
    write_csv(output / "overfit_graphs.csv", per_graph)
    torch.save(
        dict(state_dict=model.state_dict(), hyper_parameters=dict(model.hparams)),
        output / "selected.ckpt",
    )
    return rows[-1]
