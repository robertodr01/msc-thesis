"""Lightning variant of the binary Graph-EBT with an optional auxiliary loss."""

import torch
from sklearn.metrics import roc_auc_score

from graph_ebt_gm.losses import MatchingConfig, field_target, masked_mse, sampled_states
from graph_energy.lightning_module import LinkPrediction


class GradientMatchingEBT(LinkPrediction):
    def __init__(self, config, kind="ebt"):
        super().__init__(config, kind)
        if self.categorical:
            raise ValueError("Gradient matching currently supports binary logits only")
        self.matching = MatchingConfig(**config.get("gradient_matching", {}))
        if self.matching.lambda_gm and kind != "ebt":
            raise ValueError("The direct baseline has no scalar energy to match")
        self.match_rng = torch.Generator().manual_seed(config["seed"] + 300_000)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["matching_rng"] = self.match_rng.get_state()

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if "matching_rng" in checkpoint:
            self.match_rng.set_state(checkpoint["matching_rng"].cpu())

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if self.validation_pairs:
            scores, labels = (
                torch.cat(items).numpy() for items in zip(*self.validation_pairs, strict=True)
            )
            if labels.min() != labels.max():
                self.log("val_auc", float(roc_auc_score(labels, scores)))

    def components(self, batch):
        opts = self.matching
        if not opts.lambda_gm:
            ebt = super().loss(batch, training=True)
            return ebt, ebt.new_zeros(())
        x, context, nodes = (batch[k] for k in ("x", "context", "nodes"))
        observed = batch.get("context_bonds")
        decoder = self.decoder(context, nodes, observed)
        initial = batch.get("initial_logits")
        if initial is None:
            initial = decoder.initialize(self.config["refinement"]["init_std"])
        initial = initial.detach()
        epoch = self.current_epoch
        use_ebt = opts.lambda_ebt and epoch >= opts.warmup_epochs
        ebt = (
            super().loss({**batch, "initial_logits": initial}, training=True)
            if use_ebt
            else (initial.new_zeros(()))
        )
        on_policy = None
        if "on_policy" in opts.state_sampling:
            count = self.config["refinement"]["train_steps"]
            step = int(torch.randint(1, count + 1, (), generator=self.match_rng))
            on_policy = self.predict_edges(
                x, context, nodes, observed=observed, initial=initial, steps=step
            ).detach()
        labels = batch["target"][:, decoder.i, decoder.j]
        target = (opts.target_logit_magnitude * (2 * labels - 1)).masked_fill(~decoder.mask, 0)
        terms = []
        energy = self.energy(observed)
        for state in sampled_states(
            initial,
            target,
            decoder.mask,
            opts.state_sampling,
            self.match_rng,
            opts.perturb_std,
            on_policy,
        ):
            desired = field_target(opts.gradient_matching_mode, initial, target, state).detach()
            state.requires_grad_(True)
            value = energy(x, context, decoder.adjacency(state), nodes)
            velocity = -torch.autograd.grad(value.sum(), state, create_graph=True)[0]
            terms.append(
                masked_mse(velocity, desired, decoder.mask, labels, opts.matching_reduction)
            )
        return ebt, torch.stack(terms).mean()

    def loss(self, batch, training):
        if not training:
            return super().loss(batch, training=False)
        ebt, gm = self.components(batch)
        return self.matching.lambda_ebt * ebt + self.matching.lambda_gm * gm

    def training_step(self, batch, batch_idx):
        ebt, gm = self.components(batch)
        total = self.matching.lambda_ebt * ebt + self.matching.lambda_gm * gm
        stats = {
            "train_ebt_bce": ebt,
            "train_gm": gm,
            "train_total": total,
            "train_weighted_gm": self.matching.lambda_gm * gm,
        }
        self.log_dict(stats, on_epoch=True, on_step=False, batch_size=len(batch["x"]))
        return total

    def on_before_optimizer_step(self, optimizer):
        grads = [p.grad.detach().square().sum() for p in self.parameters() if p.grad is not None]
        if grads:
            self.log(
                "train_parameter_gradient_norm",
                torch.stack(grads).sum().sqrt(),
                on_step=False,
                on_epoch=True,
            )
