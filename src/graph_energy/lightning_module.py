"""Lightning orchestration for unrolled BCE and the feed-forward control."""

import lightning.pytorch as pl
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from graph_energy.models.selection import build_model
from graph_energy.refinement import Candidate, refine


class LinkPrediction(pl.LightningModule):
    def __init__(self, config, kind="ebt"):
        super().__init__()
        self.save_hyperparameters()
        self.config, self.kind = config, kind
        self.model = build_model(config["model"], kind)
        self.validation_rng = torch.Generator()

    def on_load_checkpoint(self, checkpoint):
        # Existing E1 runs may have saved an explicit weight of one.
        checkpoint["state_dict"].pop("pos_weight", None)

    def on_validation_epoch_start(self):
        self.validation_rng.manual_seed(self.config["seed"] + 1)
        self.validation_pairs = []

    def on_validation_epoch_end(self):
        if self.validation_pairs:
            scores, labels = (
                torch.cat(items).numpy() for items in zip(*self.validation_pairs, strict=True)
            )
            self.log(
                "val_ap", float(average_precision_score(labels, scores)) if labels.any() else 0.0
            )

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

    def loss(self, batch, training):
        x, context, nodes = (batch[key] for key in ("x", "context", "nodes"))
        candidate = Candidate(context, nodes)
        initial = batch.get("initial_logits")
        if initial is None and not training and self.kind != "baseline":
            initial = candidate.initialize(
                self.config["refinement"]["init_std"], self.validation_rng
            )
        logits = self.predict_edges(x, context, nodes, training=training, initial=initial)
        # Labels enter only the outer loss after refinement has produced logits.
        target = batch["target"][:, candidate.i, candidate.j]
        loss = F.binary_cross_entropy_with_logits(
            logits,
            target,
            reduction="none",
        )
        mask = candidate.mask
        if not training and self._trainer is not None and self.trainer.validating:
            self.validation_pairs.append((logits[mask].detach().cpu(), target[mask].cpu()))
        return (loss * mask).sum() / mask.sum().clamp_min(1)

    def _step(self, batch, stage):
        loss = self.loss(batch, stage == "train")
        self.log(f"{stage}_bce", loss, on_step=False, on_epoch=True, batch_size=len(batch["x"]))
        return loss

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
