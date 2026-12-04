"""Command-line entry point for molecular graph refinement."""

import argparse
from pathlib import Path

from graph_energy.data.prepare import prepare
from graph_energy.evaluate import evaluate
from graph_energy.train import train
from graph_energy.utils.device import DeviceManager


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
    if args.command == "train":
        train(args, manager)
    else:
        evaluate(args, manager)


if __name__ == "__main__":
    main()
