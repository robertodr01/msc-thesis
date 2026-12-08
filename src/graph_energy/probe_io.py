"""Shared input validation and artifact output for offline energy probes."""

import csv
from math import isfinite

from graph_energy.data import MolecularDataModule
from graph_energy.lightning_module import LinkPrediction
from graph_energy.utils.device import DeviceManager


def valid_probe_args(limit, margins, tolerance):
    return (
        limit > 0
        and isfinite(tolerance)
        and tolerance >= 0
        and all(isfinite(margin) and margin > 0 for margin in margins)
    )


def load_probe(checkpoint, accelerator):
    manager = DeviceManager({"accelerator": accelerator})
    module = manager.move(LinkPrediction.load_from_checkpoint(checkpoint, map_location="cpu"))
    if module.kind != "ebt":
        raise ValueError("A scalar-energy checkpoint is required")
    module.eval().requires_grad_(False)
    data = MolecularDataModule(module.config["data"], module.config["seed"])
    data.setup()
    return module, data, manager


def write_probe_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
