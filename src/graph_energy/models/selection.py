"""Controlled model presets with explicit overrides in YAML."""

from graph_energy.models.joint_transformer import (
    JointDirectGraphTransformer,
    JointGraphEnergyTransformer,
)
from graph_energy.models.reference_transformer import (
    JointDirectGraphTransformer as ReferenceDirect,
)
from graph_energy.models.reference_transformer import (
    JointGraphEnergyTransformer as ReferenceEnergy,
)
from graph_energy.models.transformer import DirectGraphTransformer, GraphEnergyTransformer

EXTENSIONS = {
    "edge_aware_values": True,
    "structural_features": True,
    "activation": "silu",
    "global_pooling": "mean_variance",
    "global_energy": True,
    "symmetrize_intermediate_edges": True,
}
ABLATIONS = {
    "js-core": {},
    "js-edge-value": {"edge_aware_values": True},
    "js-structural": {"structural_features": True},
    "js-smooth": {"activation": "silu"},
    "js-pooling": {"global_pooling": "mean_variance"},
    "js-global-energy": {"global_energy": True},
    "js-symmetry": {"symmetrize_intermediate_edges": True},
    "js-extended": EXTENSIONS,
}
CORE_OPTIONS = {
    "edge_aware_values": False,
    "structural_features": False,
    "activation": "relu",
    "global_pooling": "reference_statistics",
    "global_energy": False,
    "symmetrize_intermediate_edges": False,
}
LEGACY = ("e1", "edge-values", "js-static", "js-dynamic", "js-film", "js-global", "js-full")
VARIANTS = (*LEGACY, *ABLATIONS)


def model_options(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown architecture variant: {variant}")
    if variant in ABLATIONS:
        family = "joint_core" if variant == "js-core" else "joint_extended"
        return {"encoder": family, **CORE_OPTIONS, **ABLATIONS[variant]}
    if variant in ("e1", "edge-values"):
        return {"encoder": "original", "edge_aware_values": variant == "edge-values"}
    level = LEGACY.index(variant)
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
    elif name in ("joint_core", "joint_extended"):
        cls = ReferenceEnergy if kind == "ebt" else ReferenceDirect
        if kind == "baseline" and options.pop("global_energy", False):
            raise ValueError("A direct predictor has no global energy readout")
        defaults = CORE_OPTIONS if name == "joint_core" else EXTENSIONS
        options = {**defaults, **options}
        if kind == "baseline":
            options.pop("global_energy")
        if name == "joint_core" and any(
            options[key] != value for key, value in CORE_OPTIONS.items() if key in options
        ):
            raise ValueError("Use joint_extended to enable architectural extensions")
    else:
        raise ValueError(f"Unknown encoder: {name}")
    return cls(**options)
