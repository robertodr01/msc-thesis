"""Measure fit and ordinary inference independently of diagnostic rollouts."""

from statistics import mean
from time import perf_counter

import lightning.pytorch as pl
import torch

from graph_energy.refinement import refine


def allocated(manager):
    if manager.accelerator == "mps":
        return torch.mps.current_allocated_memory()
    if manager.accelerator == "cuda":
        return torch.cuda.memory_allocated(manager.device)
    return None


class FitProfile(pl.Callback):
    def __init__(self, manager, track_memory=True):
        self.manager = manager
        self.track_memory = track_memory
        self.epochs = []
        self.validation = 0.0
        self.train_since = None
        self.batches = 0
        self.graphs = 0
        self.timings = []
        self.memory = []

    def now(self):
        self.manager.synchronize()
        return perf_counter()

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start = self.train_since = self.now()
        self.active = 0.0

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.graphs += len(batch["x"])
        self.batches += 1
        if 0 < batch_idx <= 3:
            self.batch_start = self.now()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if 0 < batch_idx <= 3:
            self.timings.append(self.now() - self.batch_start)
            memory = allocated(self.manager) if self.track_memory else None
            if memory is not None:
                self.memory.append(memory)

    def on_validation_start(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self.val_start = self.now()
            if self.train_since is not None:
                self.active += self.val_start - self.train_since
                self.train_since = None

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self.validation += self.now() - self.val_start

    def on_train_epoch_end(self, trainer, pl_module):
        end = self.now()
        if self.train_since is not None:
            self.active += end - self.train_since
        self.train_since = None
        self.epochs.append(
            {"wall_seconds": end - self.epoch_start, "training_seconds": self.active}
        )

    def summary(self, trainer, steps, fit_seconds):
        train = sum(epoch["training_seconds"] for epoch in self.epochs)
        return {
            "fit_wall_seconds": fit_seconds,
            "training_only_seconds": train,
            "validation_seconds": self.validation,
            "epochs": self.epochs,
            "optimizer_updates": trainer.global_step,
            "graphs": self.graphs,
            "energy_evaluations": steps * self.batches,
            "inner_gradients": steps * self.batches,
            "sampled_batch_seconds_mean": mean(self.timings) if self.timings else None,
            "graphs_per_training_second": self.graphs / train if train else None,
            "max_sampled_allocated_bytes": max(self.memory, default=None),
        }


@torch.no_grad()
def profile_inference(module, loader, manager, budgets, track_memory=True):
    rng = torch.Generator().manual_seed(module.config["seed"] + 2)
    samples = []
    for batch in loader:
        x, context, nodes = manager.move(tuple(batch[k] for k in ("x", "context", "nodes")))
        observed = manager.move(batch["context_bonds"]) if module.typed else None
        z = module.decoder(context, nodes, observed).initialize(
            module.config["refinement"]["init_std"], rng
        )
        samples.append((x, context, nodes, z, observed))
        if len(samples) == 4:
            break
    profile = {}
    for step in budgets:
        x, context, nodes, z, observed = samples[0]
        manager.synchronize()
        start = perf_counter()
        module.predict_edges(x, context, nodes, initial=z, steps=step, observed=observed)
        manager.synchronize()
        warmup = perf_counter() - start
        durations, memory = [], []
        for x, context, nodes, z, observed in samples:
            manager.synchronize()
            start = perf_counter()
            module.predict_edges(x, context, nodes, initial=z, steps=step, observed=observed)
            manager.synchronize()
            durations.append(perf_counter() - start)
            value = allocated(manager) if track_memory else None
            if value is not None:
                memory.append(value)
        graphs = sum(len(batch[0]) for batch in samples)
        seconds = sum(durations)
        profile[step] = {
            "warmup_seconds": warmup,
            "seconds": seconds,
            "graphs": graphs,
            "seconds_per_graph": seconds / graphs,
            "seconds_per_graph_per_step": seconds / (graphs * step) if step else None,
            "energy_evaluations": step * len(samples),
            "inner_gradients": step * len(samples),
            "direct_forwards": len(samples) if module.kind == "baseline" else 0,
            "max_sampled_allocated_bytes": max(memory, default=None),
        }
    if module.kind == "ebt" and max(budgets):
        x, context, nodes, z, observed = samples[0]
        step = max(budgets)
        times = {"energy_seconds": 0.0, "gradient_seconds": 0.0}
        refine(
            module.energy(observed),
            x,
            context,
            nodes,
            step,
            module.config["refinement"]["step_size"],
            initial=z,
            decoder=module.decoder(context, nodes, observed),
            synchronize=manager.synchronize,
            timings=times,
        )
        profile[step]["component_sample"] = times | {
            "batch_size": len(x),
            "steps": step,
            "candidate_shape": list(z.shape),
        }
    return profile
