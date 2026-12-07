"""Lightning orchestration for unrolled BCE and the feed-forward control."""

from functools import partial

import lightning.pytorch as pl
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from graph_energy.data import BOND_CLASSES
from graph_energy.models.bond_completion import BondCompletion
from graph_energy.models.selection import build_model
from graph_energy.refinement import Candidate, CategoricalCandidate, existence_logits, refine


class LinkPrediction(pl.LightningModule):
    def __init__(self, config, kind="ebt"):
        super().__init__()
        self.save_hyperparameters()
        self.config, self.kind = config, kind
        task = config.get("task", {})
        self.typed = task.get("representation", "binary") == "bond_types"
        self.categorical = task.get("prediction", "binary") == "categorical"
        if task.get("representation", "binary") not in ("binary", "bond_types"):
            raise ValueError("Unsupported context representation")
        if task.get("prediction", "binary") not in ("binary", "categorical"):
            raise ValueError("Unsupported prediction space")
        if self.categorical and not self.typed:
            raise ValueError("Categorical prediction needs observed bond classes")
        self.classes = task.get("num_edge_classes", BOND_CLASSES)
        if self.typed and self.classes < 2:
            raise ValueError("Bond completion needs at least two categories")
        prior = config.get("refinement", {}).get("class_prior")
        strategy = config.get("refinement", {}).get("initialization", "gaussian")
        if strategy not in ("gaussian", "training_prior") or (
            strategy != "gaussian" and not self.categorical
        ):
            raise ValueError("Invalid candidate initialization for task")
        if strategy == "training_prior" and (
            prior is None or len(prior) != self.classes or min(prior) <= 0
        ):
            raise ValueError("A positive training-set prior is required for every class")
        self.prior = prior if strategy == "training_prior" else None
        self.model = (
            BondCompletion(config["model"], self.classes, self.categorical, kind == "baseline")
            if self.typed
            else build_model(config["model"], kind)
        )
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

    def decoder(self, context, nodes, observed=None):
        if self.typed and observed is None:
            raise ValueError("Observed bond categories are required")
        if self.categorical:
            return CategoricalCandidate(context, nodes, observed, self.classes, self.prior)
        return Candidate(context, nodes)

    def energy(self, observed=None):
        return partial(self.model, observed=observed) if self.typed else self.model

    def binary_scores(self, logits):
        return existence_logits(logits) if self.categorical else logits

    def predict_edges(
        self, x, context, nodes, *, observed=None, training=False, initial=None, steps=None
    ):
        candidate = self.decoder(context, nodes, observed)
        if self.kind == "baseline":
            scores = (
                self.model.direct_logits(x, context, nodes, observed)
                if self.typed
                else self.model(x, context, nodes)
            )
            return scores[:, candidate.i, candidate.j]
        cfg = self.config["refinement"]
        budget = cfg["train_steps"] if steps is None else steps
        logits, _ = refine(
            self.energy(observed),
            x,
            context,
            nodes,
            budget,
            cfg["step_size"],
            cfg["init_std"],
            training=training,
            initial=initial,
            decoder=candidate,
        )
        return logits

    def loss(self, batch, training):
        x, context, nodes = (batch[key] for key in ("x", "context", "nodes"))
        observed = batch.get("context_bonds")
        candidate = self.decoder(context, nodes, observed)
        initial = batch.get("initial_logits")
        if initial is None and not training and self.kind != "baseline":
            initial = candidate.initialize(
                self.config["refinement"]["init_std"], self.validation_rng
            )
        logits = self.predict_edges(
            x, context, nodes, observed=observed, training=training, initial=initial
        )
        # Labels enter only the outer loss after refinement has produced logits.
        target = batch["target"][:, candidate.i, candidate.j]
        if self.categorical:
            classes = batch["target_bonds"][:, candidate.i, candidate.j]
            loss = F.cross_entropy(logits.transpose(1, 2), classes, reduction="none")
        else:
            loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        mask = candidate.mask
        if not training and self._trainer is not None and self.trainer.validating:
            scores = self.binary_scores(logits)
            self.validation_pairs.append((scores[mask].detach().cpu(), target[mask].cpu()))
        return (loss * mask).sum() / mask.sum().clamp_min(1)

    def _step(self, batch, stage):
        loss = self.loss(batch, stage == "train")
        objective = "ce" if self.categorical else "bce"
        self.log(
            f"{stage}_{objective}", loss, on_step=False, on_epoch=True, batch_size=len(batch["x"])
        )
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
        observed = batch.get("context_bonds")
        return self.decoder(context, nodes, observed).adjacency(
            self.predict_edges(x, context, nodes, observed=observed, steps=steps)
        )

    def configure_optimizers(self):
        cfg = self.config["training"]
        return torch.optim.AdamW(
            self.model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
