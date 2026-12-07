"""Freeze a cohort outside the declared Graph-EBT experiment populations."""

import argparse
import hashlib
import json
from functools import cache
from pathlib import Path

import torch
from torch_molecule.datasets import load_dataset

from graph_energy.data import molecule_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--prior-samples", type=int, default=10_000)
    parser.add_argument("--size", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if min(args.prior_samples, args.size) < 1:
        parser.error("Sample counts must be positive")
    data = load_dataset("qm9", targets=[], local_dir="data/catalog")
    smiles = sorted(set(data.data))

    @cache
    def eligible(value):
        return molecule_graph(value, 9) is not None

    def sampled(seed, size, exclude):
        selected = []
        order = torch.randperm(len(smiles), generator=torch.Generator().manual_seed(seed))
        for index in order.tolist():
            value = smiles[index]
            if value not in exclude and eligible(value):
                selected.append(value)
                if len(selected) == size:
                    return selected
        raise ValueError("Not enough eligible molecules")

    prior = set()
    for seed in args.prior_seeds:
        prior.update(sampled(seed, args.prior_samples, set()))
    reserve = sampled(args.seed, args.size, prior)
    digest = hashlib.sha256("\n".join(reserve).encode()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(
            {
                "smiles": reserve,
                "sha256": digest,
                "seed": args.seed,
                "excluded_seeds": args.prior_seeds,
                "excluded_size_per_seed": args.prior_samples,
            },
            stream,
            indent=2,
        )
    print(f"Reserved {len(reserve)} molecules. SHA256 {digest}")


if __name__ == "__main__":
    main()
