"""Matched training and fixed-corruption overfit routines."""

from dataclasses import asdict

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
        self.network = GraphEnergyTransformer(**model, edge_dim=2 * BOND_CLASSES - 1)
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
        self.val_rng = torch.Generator().manual_seed(seed + 1)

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
            initial, hits = self.replay.mix(keys, initial, self.spec.replay_probability, rng)
        updates = []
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
        )
        if use_replay:
            self.replay.add(keys, post[-1])
        target = batch["target"][:, candidate.i, candidate.j]
        mask = candidate.mask

        def ce(logits):
            per_pair = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
            return (per_pair * mask).sum() / mask.sum().clamp_min(1)

        final = ce(post[-1])
        loss = (
            torch.stack([ce(z) for z in post]).mean() if self.spec.supervision == "mean" else final
        )
        return loss, final, len(post), hits, updates

    def training_step(self, batch, batch_idx):
        loss, final, steps, hits, updates = self.objective(batch, True)
        size = len(batch["x"])
        self.log("train_ce", final, prog_bar=True, on_epoch=True, on_step=False, batch_size=size)
        self.log("train_steps", float(steps), on_epoch=True, on_step=True, batch_size=size)
        self.log("replay_hits", float(hits), on_epoch=True, on_step=True, batch_size=size)
        self.log("alpha", self.alpha.detach(), on_epoch=True, on_step=False, batch_size=size)
        for key, values in zip(
            ("train_noise_norm", "train_update_norm"), zip(*updates, strict=True), strict=True
        ):
            self.log(key, torch.stack(values).mean(), on_epoch=True, on_step=True, batch_size=size)
        return loss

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
        return torch.optim.AdamW(groups, lr=base, weight_decay=self.optimization["weight_decay"])


def load_aligned(path, proposer=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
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
