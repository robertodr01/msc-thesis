"""Conditional evaluation of categorical checkpoints using fixed atom inventories."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from rdkit import Chem
from sklearn.metrics import roc_auc_score

from graph_energy.bond_metrics import categorical_metrics
from graph_energy.bond_plots import plot_bond_panels
from graph_energy.data import ATOMS, BOND_TYPES, MolecularDataModule
from graph_energy.lightning_module import LinkPrediction
from graph_energy.metrics import link_metrics
from graph_energy.profiling import allocated
from graph_energy.refinement import existence_logits, refine
from graph_energy.utils.device import DeviceManager


def molecule_result(atoms, bonds):
    """Sanitize the full predicted graph without repairing or filtering fragments."""
    builder = Chem.RWMol()
    for atom in atoms:
        builder.AddAtom(Chem.Atom(int(atom)))
    for i, j in zip(*np.nonzero(np.triu(bonds, 1)), strict=True):
        kind = int(bonds[i, j])
        builder.AddBond(int(i), int(j), BOND_TYPES[kind - 1])
        if kind == 4:
            builder.GetAtomWithIdx(int(i)).SetIsAromatic(True)
            builder.GetAtomWithIdx(int(j)).SetIsAromatic(True)
            builder.GetBondBetweenAtoms(int(i), int(j)).SetIsAromatic(True)
    molecule = builder.GetMol()
    connected = len(Chem.GetMolFrags(molecule)) == 1
    try:
        Chem.SanitizeMol(molecule)
    except (ValueError, RuntimeError) as error:
        return None, connected, type(error).__name__
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False), connected, None


def retained_substructure(target, nodes, fraction, generator):
    """Keep all target bonds induced by a connected sample of the valid nodes."""
    target = target.cpu()
    count = int(nodes.sum())
    needed = max(1, round(count * fraction))
    selected = torch.zeros(len(nodes), dtype=torch.bool)
    active = nodes.cpu().nonzero().flatten()
    selected[active[torch.randint(len(active), (), generator=generator)]] = True
    for _ in range(needed - 1):
        frontier = (target[selected].ne(0).any(0) & ~selected).nonzero().flatten()
        if not len(frontier):
            break
        selected[frontier[torch.randint(len(frontier), (), generator=generator)]] = True
    return target.masked_fill(~(selected[:, None] & selected[None, :]), 0)


def choose_restarts(energies, errors, validity, random_index):
    return {
        "energy": int(np.argmin(energies)),
        "first": 0,
        "random": random_index,
        "oracle_target": int(np.argmin(errors)),
        "oracle_valid_connected": int(np.argmax(validity)),
    }


def evaluate(module, loader, manager, output, steps, restarts, limit, seed):
    generator = torch.Generator().manual_seed(seed)
    selection_rng = np.random.default_rng(seed)
    all_rows = []
    summaries = []
    stored = {
        (k, m, policy): []
        for k in steps
        for m in restarts
        for policy in ("energy", "first", "random", "oracle_target", "oracle_valid_connected")
    }
    chemistry_seconds = 0.0
    benchmark = {}
    memory = {}
    alternative_example = None
    graphs = batches = 0
    for batch in loader:
        remaining = limit - graphs
        if remaining <= 0:
            break
        batch = {key: value[:remaining] for key, value in batch.items()}
        x, context, nodes, observed = manager.move(
            tuple(batch[key] for key in ("x", "context", "nodes", "context_bonds"))
        )
        decoder = module.decoder(context, nodes, observed)
        energy_model = module.energy(observed)
        records = {k: [] for k in steps}
        matched_energy = {k: [] for k in steps}
        initial = [
            decoder.initialize(module.config["refinement"]["init_std"], generator)
            for _ in range(max(restarts))
        ]
        step_size = module.config["refinement"]["step_size"]
        if batches == 0:
            for step in steps:
                durations = []
                allocation = []
                for z in [initial[0], *initial]:
                    manager.synchronize()
                    start = perf_counter()
                    final, _ = refine(
                        energy_model, x, context, nodes, step, step_size, initial=z, decoder=decoder
                    )
                    with torch.no_grad():
                        energy_model(x, context, decoder.adjacency(final), nodes)
                    manager.synchronize()
                    durations.append(perf_counter() - start)
                    allocation.append(allocated(manager))
                for m in restarts:
                    benchmark[step, m] = sum(durations[1 : m + 1]) / len(x)
                    values = [value for value in allocation[1 : m + 1] if value is not None]
                    memory[step, m] = max(values, default=None)
        for z in initial:
            _, trace = refine(
                energy_model,
                x,
                context,
                nodes,
                max(steps),
                module.config["refinement"]["step_size"],
                initial=z,
                capture=steps,
                decoder=decoder,
                synchronize=manager.synchronize,
            )
            for step in steps:
                logits, energy, gradient_norm, *_ = trace[step]
                with torch.no_grad():
                    hard = torch.nn.functional.one_hot(logits.argmax(-1), decoder.classes)
                    relaxed = decoder.adjacency(hard.to(x.dtype) * 4)
                    matched_energy[step].append(energy_model(x, context, relaxed, nodes).cpu())
                records[step].append(
                    (
                        logits.cpu(),
                        energy.cpu(),
                        decoder.adjacency(logits).argmax(-1).cpu(),
                        gradient_norm.cpu(),
                    )
                )
        clock = perf_counter()
        target = batch["target_bonds"]
        masks = decoder.mask.cpu().numpy()
        i, j = decoder.i.cpu(), decoder.j.cpu()
        with torch.no_grad():
            packed = manager.move(target[:, i, j])
            relaxed = torch.nn.functional.one_hot(packed, decoder.classes).to(x.dtype) * 4
            target_energy = energy_model(x, context, decoder.adjacency(relaxed), nodes).cpu()
        for idx in range(len(x)):
            valid = batch["nodes"][idx]
            atoms = [ATOMS[k] for k in batch["x"][idx, valid].argmax(-1).tolist()]
            y = target[idx][valid][:, valid].numpy()
            observed_types = batch["context_bonds"][idx][valid][:, valid].numpy()
            canonical, _, _ = molecule_result(atoms, y)
            expected = target[idx, i, j].numpy()
            if graphs == 0 and idx == 0:
                panels = {"Observed": observed_types, "Target": y}
                for r, (_, energy, matrix, _) in enumerate(records[max(steps)][:4]):
                    bonds = matrix[idx][valid][:, valid].numpy()
                    smiles, connected, _ = molecule_result(atoms, bonds)
                    status = "connected" if smiles and connected else "invalid/disconnected"
                    panels[f"R{r}: {float(energy[idx]):.2f}\n{status}"] = bonds
                example_panels = (batch["x"][idx, valid].argmax(-1).tolist(), panels)
            for step, candidates in records.items():
                details = []
                for restart, (_, energy, dense, gradient_norm) in enumerate(candidates):
                    bonds = dense[idx][valid][:, valid].numpy()
                    smiles, connected, failure = molecule_result(atoms, bonds)
                    preserve = bool(
                        np.all(bonds[observed_types != 0] == observed_types[observed_types != 0])
                    )
                    wrong = int(np.count_nonzero(np.triu(bonds != y, 1)))
                    row = {
                        "graph": graphs + idx,
                        "step": step,
                        "restart": restart,
                        "energy": float(energy[idx]),
                        "gradient_norm": float(gradient_norm[idx]),
                        "matched_confidence_energy": float(matched_energy[step][restart][idx]),
                        "target_energy_at_margin_4": float(target_energy[idx]),
                        "categorical_errors": wrong,
                        "binary_errors": int(np.count_nonzero(np.triu((bonds > 0) != (y > 0), 1))),
                        "bond_count": int(np.count_nonzero(np.triu(bonds, 1))),
                        "valid": smiles is not None,
                        "connected": connected,
                        "valid_connected": smiles is not None and connected,
                        "context_preserved": preserve,
                        "inventory_preserved": True,
                        "exact": wrong == 0,
                        "canonical_exact": smiles is not None and smiles == canonical,
                        "alternative": bool(
                            canonical is not None
                            and smiles is not None
                            and connected
                            and preserve
                            and smiles != canonical
                        ),
                        "smiles": smiles,
                        "sanitization_error": failure,
                    }
                    details.append(row)
                    all_rows.append(row)
                    if row["alternative"] and alternative_example is None:
                        alternative_example = (
                            batch["x"][idx, valid].argmax(-1).tolist(),
                            {
                                "Observed": observed_types,
                                "Target": y,
                                f"Valid alt., K={step}, energy={float(energy[idx]):.2f}": bonds,
                            },
                        )
                for m in restarts:
                    prefix = details[:m]
                    diversity = len({r["smiles"] for r in prefix if r["valid_connected"]})
                    choices = choose_restarts(
                        [r["energy"] for r in prefix],
                        [r["categorical_errors"] for r in prefix],
                        [r["valid_connected"] for r in prefix],
                        int(selection_rng.integers(m)),
                    )
                    for policy, chosen in choices.items():
                        stored[step, m, policy].append(
                            (
                                details[chosen],
                                candidates[chosen][0][idx].numpy(),
                                expected,
                                masks[idx],
                                diversity,
                            )
                        )
        chemistry_seconds += perf_counter() - clock
        graphs += len(x)
        batches += 1
    verifier = []
    for step in steps:
        groups = {}
        for row in all_rows:
            if row["step"] == step:
                groups.setdefault((row["graph"], row["bond_count"]), []).append(row)
        differences = [
            invalid["matched_confidence_energy"] - valid["matched_confidence_energy"]
            for group in groups.values()
            for valid in group
            if valid["valid_connected"]
            for invalid in group
            if not invalid["valid_connected"]
        ]
        rows = [r for r in all_rows if r["step"] == step]
        labels = [r["valid_connected"] for r in rows]
        correlations = []
        for group in groups.values():
            energy = [r["matched_confidence_energy"] for r in group]
            error = [r["categorical_errors"] for r in group]
            if len(set(energy)) > 1 and len(set(error)) > 1:
                correlations.append(float(np.corrcoef(energy, error)[0, 1]))
        verifier.append(
            {
                "step": step,
                "same_density_pairs": len(differences),
                "same_density_energy_error_pearson": float(np.mean(correlations))
                if correlations
                else None,
                "same_density_valid_wins": float(np.mean(np.array(differences) > 0))
                if differences
                else None,
                "valid_connected_auroc": float(roc_auc_score(labels, [-r["energy"] for r in rows]))
                if len(set(labels)) == 2
                else None,
            }
        )
    for (step, m, policy), values in stored.items():
        details, logits, targets, masks, diversity = zip(*values, strict=True)
        logits, targets, masks = map(np.stack, (logits, targets, masks))
        binary = existence_logits(torch.from_numpy(logits)).numpy()
        summary = link_metrics(binary, targets > 0, masks)
        category = categorical_metrics(logits, targets, masks)
        totals = {
            key: float(np.mean([row[key] for row in details]))
            for key in (
                "valid",
                "connected",
                "valid_connected",
                "context_preserved",
                "inventory_preserved",
                "exact",
                "canonical_exact",
                "alternative",
            )
        }
        summaries.append(
            {
                "step": step,
                "restarts": m,
                "policy": policy,
                **totals,
                "binary_ap": summary["average_precision"],
                "binary_bce": summary["bce"],
                "categorical_accuracy": category["categorical_accuracy"],
                "mean_distinct_valid_connected": float(np.mean(diversity)),
                "mean_distinct_valid_connected_fraction": float(np.mean(diversity)) / m,
                "mean_energy": float(np.mean([row["energy"] for row in details])),
                "mean_gradient_norm": float(np.mean([row["gradient_norm"] for row in details])),
                "profile_seconds_per_graph": benchmark[step, m],
                "max_sampled_allocated_bytes": memory[step, m],
                "energy_evaluations": (step + 1) * batches * m,
                "gradient_evaluations": step * batches * m,
            }
        )
    for filename, rows in (
        ("conditional_metrics.csv", summaries),
        ("restart_candidates.csv", all_rows),
        ("energy_verifier.csv", verifier),
    ):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plot_bond_panels(*example_panels, output / "restart_molecule.png")
    if alternative_example is not None:
        plot_bond_panels(*alternative_example, output / "alternative_molecule.png")
    (output / "evaluation_cost.json").write_text(
        json.dumps(
            {
                "graphs": graphs,
                "rdkit_and_metric_collection_seconds": chemistry_seconds,
                "note": "Latency measured on the first batch after warm-up per refinement budget.",
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 1, 2, 3, 4, 8, 16, 32, 64])
    parser.add_argument("--restarts", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--evaluation-manifest", type=Path)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.6])
    parser.add_argument("--protocol", choices=("random", "substructure"), default="random")
    parser.add_argument(
        "--initialization",
        choices=("checkpoint", "gaussian", "training_prior"),
        default="checkpoint",
    )
    args = parser.parse_args()
    if min(args.steps) < 0 or min(args.restarts) < 1 or args.limit < 1:
        parser.error("Invalid evaluation budget")
    if any(not 0 <= rate <= 1 for rate in args.rates):
        parser.error("Rates must be in [0, 1]")
    manager = DeviceManager({"accelerator": args.accelerator})
    module = manager.move(LinkPrediction.load_from_checkpoint(args.checkpoint, map_location="cpu"))
    if not module.categorical or module.kind != "ebt" or module.classes != len(BOND_TYPES) + 1:
        parser.error("A five-category QM9 EBT checkpoint is required")
    module.eval().requires_grad_(False)
    config = module.config
    if args.evaluation_manifest:
        config["data"]["evaluation_manifest"] = str(args.evaluation_manifest)
    data = MolecularDataModule(config["data"], config["seed"])
    data.setup()
    if args.initialization == "gaussian":
        module.prior = None
    if args.initialization == "training_prior":
        module.prior = config["refinement"].get("class_prior")
        if module.prior is None:
            parser.error("Checkpoint lacks the saved training class prior")
    for rate in args.rates:
        split = data.splits["test"]
        split.rate = rate
        loader = data.test_dataloader()
        if args.protocol == "substructure":

            def structured(rate=rate):
                generator = torch.Generator().manual_seed(config["seed"] + 200_000)
                for batch in data.test_dataloader():
                    batch["context_bonds"] = torch.stack(
                        [
                            retained_substructure(target, nodes, 1 - rate, generator)
                            for target, nodes in zip(
                                batch["target_bonds"], batch["nodes"], strict=True
                            )
                        ]
                    )
                    batch["context"] = batch["context_bonds"].gt(0).float()
                    yield batch

            loader = structured()
        output = args.output / f"{args.protocol}-{rate:g}"
        output.mkdir(parents=True, exist_ok=False)
        settings = vars(args) | {
            "checkpoint": str(args.checkpoint),
            "output": str(output),
            "evaluation_manifest": str(args.evaluation_manifest)
            if args.evaluation_manifest
            else None,
            "rate": rate,
        }
        (output / "config.json").write_text(json.dumps(settings, indent=2))
        (output / "hardware.json").write_text(json.dumps(manager.metadata(), indent=2))
        evaluate(
            module,
            loader,
            manager,
            output,
            sorted(set(args.steps)),
            sorted(set(args.restarts)),
            args.limit,
            config["seed"] + 2,
        )


if __name__ == "__main__":
    main()
