"""Controlled model presets with explicit overrides in YAML."""

from graph_energy.models.joint_transformer import (
    JointDirectGraphTransformer,
    JointGraphEnergyTransformer,
)
from graph_energy.models.transformer import DirectGraphTransformer, GraphEnergyTransformer

VARIANTS = ("e1", "edge-values", "js-static", "js-dynamic", "js-film", "js-global", "js-full")


def model_options(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown architecture variant: {variant}")
    if variant in ("e1", "edge-values"):
        return {"encoder": "original", "edge_aware_values": variant == "edge-values"}
    level = VARIANTS.index(variant)
    return {
        "encoder": "joint_structural",
        "dynamic_edges": level >= 3,
        "film_attention": level >= 4,
        "global_state": level >= 5,
        "structural_global_features": level >= 5,
        "global_conditioning": level >= 5,
        "global_energy": level >= 6,
    }


def build_model(config, kind):
    options = dict(config)
    name = options.pop("encoder", "original")
    if name == "original":
        cls = GraphEnergyTransformer if kind == "ebt" else DirectGraphTransformer
    elif name == "joint_structural":
        cls = JointGraphEnergyTransformer if kind == "ebt" else JointDirectGraphTransformer
    else:
        raise ValueError(f"Unknown encoder: {name}")
    return cls(**options)
