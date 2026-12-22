"""Fixed training cohorts evaluated with fresh candidate draws."""

from dataclasses import replace

import numpy as np
import torch
from graph_ebt_rwpe.completion import graph_metrics, presence_logits
from graph_ebt_rwpe.experiment import write_csv
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from graph_ebt_aligned.dynamics import TypedCandidate, initialize, refine
from graph_ebt_aligned.training import Indexed


def sparse_overfit(module, dataset, manager, output, iterations, count, cutoff):
    batch = next(
        iter(DataLoader(Subset(Indexed(dataset, fixed=True), range(count)), batch_size=count))
    )
    batch = manager.move(batch)
    inputs = tuple(batch[k] for k in ("x", "context", "nodes"))
    candidate = TypedCandidate(*inputs[1:])
    target = batch["target"][:, candidate.i, candidate.j].cpu().numpy()
    mask = candidate.mask.cpu().numpy()
    positive = (target > 0) & mask
    module = manager.move(module).train()
    optimizer = module.configure_optimizers()
    rows = []
    milestones = {0, 1, 10, 25, 50, 100, iterations}
    for iteration in tqdm(range(iterations + 1), desc=f"Fixed {count} graphs"):
        if iteration in milestones:
            module.eval()
            rng = torch.Generator().manual_seed(module.seed + 20)
            spec = replace(module.spec, noise_eval=0, steps=8)
            eval_rows = {i: [] for i in (0, 1, 3, 8)}
            for _ in range(8):
                initial = initialize(
                    candidate, rng, method="gaussian", std=module.optimization["init_std"]
                )
                post, _ = refine(
                    module.network,
                    inputs,
                    initial,
                    spec,
                    rng=rng,
                    alpha=module.alpha,
                    norm=module.norm,
                )
                for step in eval_rows:
                    z = (post[step - 1] if step else initial).detach().cpu().numpy()
                    values, _ = graph_metrics(z, target, mask, cutoff)
                    eval_rows[step].append(
                        dict(
                            ce=float(np.average(values["task_loss"], weights=mask.sum(-1))),
                            errors=float(values["errors"].mean()),
                            exact_match=float(values["exact_match"].mean()),
                            recall=float(1 - values["missing_bonds"].sum() / positive.sum()),
                            ap=float(
                                average_precision_score(positive[mask], presence_logits(z)[mask])
                            ),
                        )
                    )
            for step, parts in eval_rows.items():
                rows.append(
                    dict(
                        iteration=iteration,
                        step=step,
                        graphs=count,
                        **{k: float(np.mean([r[k] for r in parts])) for k in parts[0]},
                    )
                )
            module.train()
        if iteration < iterations:
            optimizer.zero_grad()
            loss, *_ = module.objective(batch, True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            optimizer.step()
    write_csv(output / "overfit.csv", rows)
    torch.save(
        dict(state_dict=module.state_dict(), hyper_parameters=dict(module.hparams)),
        output / "selected.ckpt",
    )
    return rows[-1]
