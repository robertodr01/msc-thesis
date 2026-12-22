"""Lightning orchestration for unrolled BCE and the feed-forward control."""

import lightning.pytorch as pl
import torch
from torch.nn import functional as F

from graph_ebt_rwpe.data import BOND_CLASSES
from graph_ebt_rwpe.models.transformer import (
    DirectGraphTransformer,
    GraphEnergyTransformer,
    TypedDirectGraphTransformer,
)
from graph_ebt_rwpe.ranking import energy_gaps, ranking_loss
from graph_ebt_rwpe.refinement import Candidate, refine


class LinkPrediction(pl.LightningModule):
    def __init__(self, config, kind="ebt"):
        super().__init__()
        self.save_hyperparameters()
        self.config, self.kind = config, kind
        cls = GraphEnergyTransformer if kind == "ebt" else DirectGraphTransformer
        self.typed = config["data"].get("typed", False)
        if self.typed and kind == "baseline":
            cls = TypedDirectGraphTransformer
        model_kwargs = dict(config["model"])
        if self.typed and kind == "ebt":
            model_kwargs["edge_dim"] = 2 * BOND_CLASSES - 1
        self.model = cls(
            **model_kwargs, rwpe=config.get("rwpe") if kind == "ebt" or self.typed else None
        )
        self.ranking = config.get("ranking", {})
        if self.ranking.get("weight", 0) and not self.typed:
            raise ValueError("Ranking supervision requires typed bond completion")
        self.loss_name = "ce" if self.typed else "bce"
        self.training_rng = torch.Generator().manual_seed(config["seed"] + 3)
        self.validation_rng = torch.Generator()

    def on_load_checkpoint(self, checkpoint):
        # Existing E1 runs may have saved an explicit weight of one.
        checkpoint["state_dict"].pop("pos_weight", None)

    def on_validation_epoch_start(self):
        self.validation_rng.manual_seed(self.config["seed"] + 1)

    def on_test_epoch_start(self):
        self.validation_rng.manual_seed(self.config["seed"] + 2)

    def predict_edges(self, x, context, nodes, *, training=False, initial=None, steps=None):
        candidate = Candidate(context, nodes)
        if self.kind == "baseline":
            logits = self.model(x, context, nodes)[:, candidate.i, candidate.j]
        else:
            cfg = self.config["refinement"]
            budget = cfg["train_steps"] if steps is None else steps
            logits, _ = refine(
                self.model,
                x,
                context,
                nodes,
                budget,
                cfg["step_size"],
                cfg["init_std"],
                training=training,
                initial=initial,
            )
        return logits

    def loss(self, batch, training, *, return_ranking=False):
        x, context, nodes = (batch[key] for key in ("x", "context", "nodes"))
        candidate = Candidate(context, nodes)
        initial = batch.get("initial_logits")
        if initial is None and self.kind != "baseline":
            initial = candidate.initialize(
                self.config["refinement"]["init_std"],
                self.training_rng if training else self.validation_rng,
            )
        logits = self.predict_edges(x, context, nodes, training=training, initial=initial)
        # Labels enter only the outer loss after refinement has produced logits.
        target = batch["target"][:, candidate.i, candidate.j]
        if self.typed:
            loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        else:
            loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        mask = candidate.mask
        task = (loss * mask).sum() / mask.sum().clamp_min(1)
        if return_ranking:
            gaps = energy_gaps(self.model, (x, context, nodes), candidate, logits, target)
            return task, ranking_loss(gaps, self.ranking["margin"])
        return task

    def _step(self, batch, stage):
        training = stage == "train"
        weight = self.ranking.get("weight", 0)
        if training and weight:
            loss, rank = self.loss(batch, training, return_ranking=True)
            self.log(
                "train_ranking",
                rank,
                on_epoch=True,
                on_step=False,
                prog_bar=True,
                batch_size=len(batch["x"]),
            )
            objective = loss + weight * rank
        else:
            loss = objective = self.loss(batch, training)
        self.log(
            f"{stage}_{self.loss_name}",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(batch["x"]),
        )
        return objective

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    def predict_step(self, batch, batch_idx):
        x, context, nodes = (batch[key] for key in ("x", "context", "nodes"))
        steps = max(self.config["refinement"]["inference_steps"])
        return Candidate(context, nodes).adjacency(
            self.predict_edges(x, context, nodes, steps=steps)
        )

    def configure_optimizers(self):
        cfg = self.config["training"]
        return torch.optim.AdamW(
            self.model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
