"""Greedy analytical refinement and trajectory diagnostics."""

import csv

import torch

from graph_energy.edits import candidates
from graph_energy.energy import analytical_energy, exact_differences


@torch.inference_mode()
def evaluate_analytical(model, batches, manager, max_steps, top_k=5, csv_path=None):
    absolute_error = action_count = regret = graph_count = 0
    initial_energy = 0.0
    methods = ("exact", "learned", "hybrid")
    final_energy = dict.fromkeys(methods, 0.0)
    diagnostics = []
    for batch in batches:
        atoms, current, _ = manager.move(batch)
        i, j, states, _, mask = candidates(atoms, current)
        exact = exact_differences(atoms, current, i, j, states)
        predicted = model(atoms, current)
        absolute_error += (predicted - exact).abs()[mask].sum().item()
        action_count += mask.sum().item()
        selected = predicted.masked_fill(~mask, torch.inf).flatten(1).argmin(1)
        optimal = exact.masked_fill(~mask, torch.inf).flatten(1).min(1).values
        regret += (exact.flatten(1).gather(1, selected[:, None])[:, 0] - optimal).sum().item()
        initial_energy += analytical_energy(atoms, current).sum().item()
        for method in methods:
            bonds = current.clone()
            active = torch.ones(len(atoms), device=atoms.device, dtype=torch.bool)
            rows = torch.arange(len(atoms), device=atoms.device)
            for step in range(max_steps + 1):
                _, _, _, _, mask = candidates(atoms, bonds)
                # Compute the full oracle for diagnostics across all three policies.
                truth = exact_differences(atoms, bonds, i, j, states)
                truth = truth.masked_fill(~mask, torch.inf).flatten(1)
                scores = model(atoms, bonds).masked_fill(~mask, torch.inf).flatten(1)
                exact_best = truth.min(1).values
                if method == "hybrid":
                    shortlist = scores.topk(min(top_k, scores.shape[1]), largest=False).indices
                    best, index = truth.gather(1, shortlist).min(1)
                    selected = shortlist.gather(1, index[:, None])[:, 0]
                else:
                    best, selected = (truth if method == "exact" else scores).min(1)
                apply = active & (best < 0) & (step < max_steps)
                selected_delta = truth.gather(1, selected[:, None])[:, 0]
                predicted_delta = scores.gather(1, selected[:, None])[:, 0]
                state_energy = analytical_energy(atoms, bonds)
                for row in active.nonzero().flatten().tolist():
                    applied = bool(apply[row])
                    optimal = exact_best[row].item()
                    delta = selected_delta[row].item()
                    reason = ""
                    if not applied:
                        if step == max_steps:
                            reason = "max_steps"
                        elif not torch.isfinite(best[row]):
                            reason = "no_candidates"
                        else:
                            reason = "no_negative_score"
                    diagnostics.append(
                        {
                            "graph_id": graph_count + row,
                            "method": method,
                            "step": step,
                            "energy": state_energy[row].item(),
                            "action_index": selected[row].item(),
                            "predicted_delta": predicted_delta[row].item(),
                            "exact_delta": delta,
                            "best_exact_delta": optimal,
                            "regret": delta - optimal,
                            "applied": applied,
                            "false_stop": reason == "no_negative_score" and optimal < 0,
                            "stop_reason": reason,
                        }
                    )
                active = apply
                if not active.any():
                    break
                # Flattened action indices encode pair first, then target bond type.
                left, right = i[selected // len(states)], j[selected // len(states)]
                replacement = torch.where(
                    active, states[selected % len(states)], bonds[rows, left, right]
                )
                bonds[rows, left, right] = bonds[rows, right, left] = replacement
            final_energy[method] += analytical_energy(atoms, bonds).sum().item()
        graph_count += len(atoms)
    if csv_path is not None and diagnostics:
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
            writer.writeheader()
            writer.writerows(diagnostics)
    return {
        "delta_mae": absolute_error / action_count,
        "mean_first_action_regret": regret / graph_count,
        "mean_initial_energy": initial_energy / graph_count,
        "methods": {
            method: {
                "mean_final_energy": final_energy[method] / graph_count,
                "applied_edits": sum(
                    row["applied"] for row in diagnostics if row["method"] == method
                ),
                "false_stops": sum(
                    row["false_stop"] for row in diagnostics if row["method"] == method
                ),
                "harmful_edits": sum(
                    row["applied"] and row["exact_delta"] > 0
                    for row in diagnostics
                    if row["method"] == method
                ),
            }
            for method in methods
        },
    }
