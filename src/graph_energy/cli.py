"""A small QM9 typed-bond reconstruction experiment."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile

import lightning.pytorch as pl
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from graph_energy.energy import analytical_energy, exact_differences
from graph_energy.utils.device import DeviceManager

BOND_TYPES = dict(
    zip(
        (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC),
        range(1, 5),
        strict=True,
    )
)


def prepare(args):
    from torch_molecule.datasets import load_dataset

    source = load_dataset(args.dataset, targets=[], local_dir=args.catalog_cache)
    rng = np.random.default_rng(args.seed)
    groups = {}
    seen = set()
    for smiles in rng.permutation(source.data):
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None or not 2 <= mol.GetNumAtoms() <= args.max_nodes:
            continue
        canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
        if canonical in seen:
            continue
        seen.add(canonical)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or canonical
        atoms = np.zeros(args.max_nodes, dtype=np.int64)
        bonds = np.zeros((args.max_nodes, args.max_nodes), dtype=np.int64)
        for atom in mol.GetAtoms():
            atoms[atom.GetIdx()] = atom.GetAtomicNum()
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bonds[i, j] = bonds[j, i] = BOND_TYPES[bond.GetBondType()]
        groups.setdefault(scaffold, []).append((atoms, bonds))
        if args.limit and len(seen) >= args.limit:
            break
    splits = [[], [], []]
    for key in rng.permutation(list(groups)):
        ratios = np.array([0.8, 0.1, 0.1])
        split = int(np.argmax(ratios * len(seen) - np.array(list(map(len, splits)))))
        splits[split].extend(groups[key])
    if not all(splits):
        raise ValueError("Need more molecules or scaffold groups for three nonempty splits")
    args.data.mkdir(parents=True, exist_ok=True)
    for name, split in zip(("train", "val", "test"), splits, strict=True):
        atoms, clean = map(np.stack, zip(*split, strict=True))
        i, j = np.triu_indices(args.max_nodes, 1)
        current = clean.copy()
        old = clean[:, i, j]
        changed = (rng.random(old.shape) < args.corruption) & (atoms[:, j] != 0)
        replacement = (old + rng.integers(1, 5, old.shape)) % 5
        current[:, i, j] = current[:, j, i] = np.where(changed, replacement, old)
        np.savez_compressed(args.data / f"{name}.npz", atoms=atoms, current=current, clean=clean)
        print(name, len(atoms))


def candidates(atoms, current):
    i, j = torch.triu_indices(atoms.shape[-1], atoms.shape[-1], 1, device=atoms.device)
    states = torch.arange(5, device=atoms.device)
    old = current[:, i, j, None]
    mask = (atoms[:, i, None] != 0) & (atoms[:, j, None] != 0) & (old != states)
    return i, j, states, old, mask


class EditModel(pl.LightningModule):
    def __init__(self, direct=False, analytical=False):
        super().__init__()
        self.save_hyperparameters()
        self.atoms = nn.Embedding(119, 32, padding_idx=0)
        self.update = nn.Linear(64, 32)
        self.head = nn.Sequential(nn.Linear(74, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, atoms, current):
        i, j, states, old, _ = candidates(atoms, current)
        h = self.atoms(atoms)
        bonds = current.to(h.dtype)
        h = self.update(torch.cat((h, bonds @ h / bonds.sum(-1, keepdim=True).clamp_min(1)), -1))
        left, right = h[:, i], h[:, j]
        pair = torch.cat((left + right, left * right), -1)
        old_type = nn.functional.one_hot(old.squeeze(-1), 5).to(h.dtype)
        target = nn.functional.one_hot(states, 5).to(h.dtype)
        features = torch.cat(
            (
                torch.cat((pair, old_type), -1)[:, :, None].expand(-1, -1, 5, -1),
                target.expand(*pair.shape[:2], -1, -1),
            ),
            -1,
        )
        return self.head(features).squeeze(-1)

    def step(self, batch, stage):
        atoms, current, clean = batch
        i, j, states, old, mask = candidates(atoms, current)
        if self.hparams.analytical:
            delta = exact_differences(atoms, current, i, j, states)
        else:
            reference = clean[:, i, j, None]
            delta = (states != reference).float() - (old != reference).float()
        scores = self(atoms, current)
        if self.hparams.direct:
            losses = nn.functional.binary_cross_entropy_with_logits(
                -scores, (delta < 0).float(), reduction="none"
            )
        else:
            losses = (scores - delta).square()
        loss = (losses * mask).sum() / mask.sum().clamp_min(1)
        self.log(f"{stage}_loss", loss, batch_size=len(atoms))
        return loss

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.step(batch, "validation")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=0.001)


def loader(args, split):
    with np.load(args.data / f"{split}.npz", allow_pickle=False) as data:
        dataset = TensorDataset(*(torch.from_numpy(data[k]) for k in ("atoms", "current", "clean")))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train")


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


def first_edit_metrics(exact, scores, mask):
    """Return per-graph regret and improvement flags for valid candidates."""
    exact, scores, mask = (value.flatten(1) for value in (exact, scores, mask))
    exact, scores, mask = (value[mask.any(dim=1)] for value in (exact, scores, mask))
    winner = scores.masked_fill(~mask, torch.inf).argmin(dim=1, keepdim=True)
    chosen = exact.gather(1, winner).squeeze(1)
    best = exact.masked_fill(~mask, torch.inf).min(dim=1).values
    return chosen - best, best < 0, chosen < 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--dataset", default="qm9")
    parser.add_argument("--catalog-cache", default="data/catalog")
    parser.add_argument("--data", type=Path, default=Path("data/qm9-smoke"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/qm9-smoke"))
    parser.add_argument("--limit", type=int, default=128, help="Use 0 for all eligible rows")
    parser.add_argument("--max-nodes", type=int, default=9)
    parser.add_argument("--corruption", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=0, help="0 disables early stopping")
    parser.add_argument(
        "--objective", choices=("reconstruction", "analytical"), default="reconstruction"
    )
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--accelerator", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    if args.patience < 0 or args.epochs < 1:
        parser.error("--patience must be nonnegative and --epochs must be positive")
    if args.top_k < 1 or args.max_steps < 0:
        parser.error("--top-k must be positive and --max-steps must be nonnegative")
    if args.command == "prepare":
        prepare(args)
        return
    manager = DeviceManager({"accelerator": args.accelerator})
    pl.seed_everything(args.seed)
    analytical = args.objective == "analytical"
    for name in ("analytical",) if analytical else ("delta", "direct"):
        path = args.output / f"{name}.ckpt"
        if args.command == "train":
            best = ModelCheckpoint(
                dirpath=args.output / "selection" / name,
                monitor="validation_loss",
                mode="min",
                save_top_k=1,
            )
            callbacks = [best]
            if args.patience:
                callbacks.append(
                    EarlyStopping(monitor="validation_loss", mode="min", patience=args.patience)
                )
            trainer = pl.Trainer(
                accelerator=manager.accelerator,
                devices=1,
                max_epochs=args.epochs,
                logger=False,
                callbacks=callbacks,
                default_root_dir=args.output,
            )
            trainer.fit(
                EditModel(direct=name == "direct", analytical=analytical),
                loader(args, "train"),
                loader(args, "val"),
            )
            copyfile(best.best_model_path, path)
            print(f"{name}: best validation loss {best.best_model_score.item():.6f} → {path}")
            continue
        model = manager.move(EditModel.load_from_checkpoint(path, map_location="cpu")).eval()
        if analytical:
            path = args.output / "refinement_diagnostics.csv"
            print(
                evaluate_analytical(
                    model, loader(args, "test"), manager, args.max_steps, args.top_k, path
                )
            )
            print(path)
            continue
        actual, predicted = [], []
        regrets = []
        eligible_count = beneficial_count = 0
        with torch.inference_mode():
            for batch in loader(args, "test"):
                atoms, current, clean = manager.move(batch)
                i, j, states, old, mask = candidates(atoms, current)
                target = clean[:, i, j, None]
                exact = (states != target).float() - (old != target).float()
                scores = model(atoms, current)
                actual.append((exact[mask] < 0).cpu().numpy())
                predicted.append((-scores[mask]).cpu().numpy())
                regret, eligible, beneficial = first_edit_metrics(exact, scores, mask)
                regrets.append(regret.cpu().numpy())
                eligible_count += eligible.sum().item()
                beneficial_count += (eligible & beneficial).sum().item()
        actual, predicted = np.concatenate(actual), np.concatenate(predicted)
        regret = np.concatenate(regrets)
        print(
            name,
            {
                "pr_auc": average_precision_score(actual, predicted),
                "f1_at_zero": f1_score(actual, np.array(predicted) > 0, zero_division=0),
                "top1_beneficial_rate_given_improvable": (
                    beneficial_count / eligible_count if eligible_count else None
                ),
                "top1_beneficial_count": beneficial_count,
                "improvable_graph_count": eligible_count,
                "graphs_with_candidates": len(regret),
                "mean_first_edit_regret": float(regret.mean()) if len(regret) else None,
            },
        )


if __name__ == "__main__":
    main()
