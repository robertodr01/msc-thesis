"""Centralized, explicit accelerator selection and device operations."""

from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch


class DeviceUnavailableError(RuntimeError):
    """Raised when an explicitly requested accelerator is unavailable."""


@dataclass(frozen=True)
class DeviceConfig:
    accelerator: str = "auto"
    fallback: str = "cpu"
    allow_fallback: bool = False
    precision: str = "fp32"
    index: int = 0


class DeviceManager:
    """Resolve devices and keep all hardware-specific behavior in one place."""

    def __init__(self, config: DeviceConfig | Mapping[str, Any] | None = None) -> None:
        if config is None:
            config = DeviceConfig()
        elif isinstance(config, Mapping):
            config = DeviceConfig(**dict(config))
        self.config = config
        self.device = self._select()

    @staticmethod
    def cuda_available() -> bool:
        return torch.cuda.is_available()

    @staticmethod
    def mps_available() -> bool:
        backend = getattr(torch.backends, "mps", None)
        return bool(backend is not None and backend.is_available())

    def _available(self, accelerator: str) -> bool:
        return {
            "cpu": True,
            "cuda": self.cuda_available(),
            "mps": self.mps_available(),
        }.get(accelerator, False)

    def _select(self) -> torch.device:
        requested = self.config.accelerator.lower()
        if requested == "auto":
            if self.cuda_available():
                return torch.device("cuda", self.config.index)
            if self.mps_available():
                return torch.device("mps")
            return torch.device("cpu")
        if requested not in {"cpu", "cuda", "mps"}:
            raise ValueError(f"Unknown accelerator {requested!r}; expected auto/cuda/mps/cpu")
        if self._available(requested):
            return torch.device(requested, self.config.index if requested == "cuda" else None)
        if self.config.allow_fallback and self._available(self.config.fallback):
            return torch.device(self.config.fallback)
        raise DeviceUnavailableError(
            f"Requested accelerator {requested!r} is unavailable. "
            "Use device.accelerator=auto or set device.allow_fallback=true explicitly."
        )

    @property
    def accelerator(self) -> str:
        return self.device.type

    def move(self, value: Any) -> Any:
        """Recursively move modules, tensors, and common nested batches."""
        if isinstance(value, (torch.Tensor, torch.nn.Module)):
            return value.to(self.device)
        if isinstance(value, Mapping):
            return type(value)((key, self.move(item)) for key, item in value.items())
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            return type(value)(*(self.move(item) for item in value))
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return type(value)(self.move(item) for item in value)
        return value

    def synchronize(self) -> None:
        if self.accelerator == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.accelerator == "mps":
            torch.mps.synchronize()

    def memory(self) -> dict[str, int | None]:
        if self.accelerator == "cuda":
            return {
                "allocated_bytes": torch.cuda.memory_allocated(self.device),
                "reserved_bytes": torch.cuda.memory_reserved(self.device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            }
        if self.accelerator == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            return {
                "allocated_bytes": torch.mps.current_allocated_memory(),
                "reserved_bytes": None,
                "peak_allocated_bytes": None,
            }
        return {"allocated_bytes": None, "reserved_bytes": None, "peak_allocated_bytes": None}

    def metadata(self) -> dict[str, Any]:
        cuda_version = torch.version.cuda
        gpu_name = None
        if self.accelerator == "cuda":
            gpu_name = torch.cuda.get_device_name(self.device)
        elif self.accelerator == "mps":
            gpu_name = "Apple Metal Performance Shaders"
        deterministic = torch.are_deterministic_algorithms_enabled()
        return {
            "selected_accelerator": self.accelerator,
            "selected_device": str(self.device),
            "torch_version": torch.__version__,
            "operating_system": platform.platform(),
            "machine": platform.machine(),
            "cuda_available": self.cuda_available(),
            "cuda_runtime": cuda_version,
            "mps_available": self.mps_available(),
            "cpu_fallback_available": True,
            "gpu_name": gpu_name,
            "precision": self.config.precision,
            "deterministic_algorithms_requested": deterministic,
            "bitwise_deterministic_expected": deterministic and self.accelerator != "mps",
            "mps_determinism_limitation": (
                "index accumulation in backward may be nondeterministic"
                if self.accelerator == "mps"
                else None
            ),
            "configuration": asdict(self.config),
        }
