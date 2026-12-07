"""Molecule-level splits and masked dense batches for molecular completion."""

import json
from pathlib import Path

import lightning.pytorch as pl
import torch
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset

ATOMS = (6, 7, 8, 9)
BOND_TYPES = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
)
BOND_CLASSES = len(BOND_TYPES) + 1


def molecule_graph(smiles, max_nodes=9, *, typed=False):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    molecule = Chem.RemoveAllHs(molecule)
    n = molecule.GetNumAtoms()
    numbers = [atom.GetAtomicNum() for atom in molecule.GetAtoms()]
    if not 2 <= n <= max_nodes or any(number not in ATOMS for number in numbers):
        return None
    if not 0 < molecule.GetNumBonds() < n * (n - 1) // 2:
        return None
    x = torch.zeros(max_nodes, len(ATOMS))
    for i, number in enumerate(numbers):
        x[i, ATOMS.index(number)] = 1
    target = torch.zeros(max_nodes, max_nodes, dtype=torch.long if typed else torch.float32)
    for bond in molecule.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if typed and bond.GetBondType() not in BOND_TYPES:
            raise ValueError(f"Unsupported bond category in {smiles}")
        target[i, j] = target[j, i] = BOND_TYPES.index(bond.GetBondType()) + 1 if typed else 1
    return x, target, torch.arange(max_nodes) < n


def prediction_mask(context, nodes):
    valid = nodes[..., :, None] & nodes[..., None, :]
    return (valid & ~context.bool()).triu(diagonal=1)


def removal_count(edge_count, rate):
    return min(edge_count, max(1, round(rate * edge_count))) if rate else 0


def corrupt(target, rate, generator=None):
    positives = target.triu(diagonal=1).nonzero()
    count = removal_count(len(positives), rate)
    chosen = positives[torch.randperm(len(positives), generator=generator)[:count]]
    context = target.clone()
    i, j = chosen.unbind(-1)
    context[i, j] = context[j, i] = 0
    return context


class LinkDataset(Dataset):
    def __init__(self, graphs, rate, seed=None):
        self.graphs, self.rate, self.seed = graphs, rate, seed

    def __len__(self):
        return len(self.graphs)

    def class_counts(self):
        positive = negative = 0
        # Corruption changes the identities of missing edges, with fixed counts per molecule.
        for _, target, nodes in self.graphs:
            n = int(nodes.sum())
            edges = int(target.count_nonzero()) // 2
            positive += removal_count(edges, self.rate)
            negative += n * (n - 1) // 2 - edges
        return {"positive": positive, "negative": negative}

    def __getitem__(self, index):
        x, target, nodes = self.graphs[index]
        generator = None if self.seed is None else torch.Generator().manual_seed(self.seed + index)
        binary = target.ne(0).float()
        context = corrupt(binary, self.rate, generator)
        sample = dict(
            x=x,
            target=binary,
            context=context,
            nodes=nodes,
            observed_mask=context.bool(),
            prediction_mask=prediction_mask(context, nodes),
        )
        if target.dtype == torch.long:
            valid = nodes[:, None] & nodes[None, :] & ~torch.eye(len(nodes), dtype=torch.bool)
            sample.update(
                target_bonds=target,
                target_bond_onehot=torch.nn.functional.one_hot(target, BOND_CLASSES)
                * valid[..., None],
                context_bonds=target.masked_fill(~context.bool(), 0),
            )
        return sample


class MolecularDataModule(pl.LightningDataModule):
    def __init__(self, config, seed):
        super().__init__()
        self.cfg, self.seed = config, seed

    def setup(self, stage=None):
        if hasattr(self, "splits"):
            return
        from torch_molecule.datasets import load_dataset

        cfg = self.cfg
        if not cfg["remove_hydrogens"] or not 0 <= cfg["corruption_rate"] <= 1:
            raise ValueError("Heavy atoms are required and corruption_rate must be in [0, 1]")
        ratios = [cfg[f"{name}_ratio"] for name in ("train", "val", "test")]
        if min(ratios) <= 0 or abs(sum(ratios) - 1) > 1e-8:
            raise ValueError("Split ratios must be positive and sum to one")
        source = load_dataset(cfg["dataset"].lower(), targets=[], local_dir=cfg["cache"])
        # TorchMolecule supplies canonical SMILES. Sort before shuffling for stable splits.
        smiles = sorted(set(source.data))
        order = torch.randperm(len(smiles), generator=torch.Generator().manual_seed(self.seed))
        graphs = []
        used = set()
        for index in order.tolist():
            graph = molecule_graph(
                smiles[index], cfg["max_nodes"], typed=cfg.get("typed_bonds", False)
            )
            if graph is not None:
                graphs.append(graph)
                used.add(smiles[index])
            if cfg["max_samples"] and len(graphs) >= cfg["max_samples"]:
                break
        a = int(len(graphs) * ratios[0])
        b = a + int(len(graphs) * ratios[1])
        if not 0 < a < b < len(graphs):
            raise ValueError("Need more eligible molecules for three non-empty splits")
        rate = cfg["corruption_rate"]
        self.splits = {
            "train": LinkDataset(graphs[:a], rate),
            "val": LinkDataset(graphs[a:b], rate, self.seed + 100_000),
            "test": LinkDataset(graphs[b:], rate, self.seed + 200_000),
        }
        if manifest := cfg.get("evaluation_manifest"):
            specification = json.loads(Path(manifest).read_text())
            cohort = specification["smiles"]
            if not cohort or len(set(cohort)) != len(cohort) or used.intersection(cohort):
                raise ValueError(
                    "Evaluation cohort must be nonempty, unique and unseen in this split"
                )
            reserved = [
                molecule_graph(value, cfg["max_nodes"], typed=cfg.get("typed_bonds", False))
                for value in cohort
            ]
            if any(graph is None for graph in reserved):
                raise ValueError("Ineligible molecule in evaluation cohort")
            self.splits["test"] = LinkDataset(
                reserved, rate, specification.get("corruption_seed", 20_261_207)
            )

    def _loader(self, split):
        return DataLoader(
            self.splits[split],
            batch_size=self.cfg["batch_size"],
            num_workers=self.cfg["num_workers"],
            shuffle=split == "train",
        )

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        return self._loader("val")

    def test_dataloader(self):
        return self._loader("test")

    def predict_dataloader(self):
        return self.test_dataloader()
