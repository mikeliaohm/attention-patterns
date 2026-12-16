"""Device selection (cuda, then mps, then cpu) and device-aware helpers."""
from __future__ import annotations

import platform
from dataclasses import dataclass, asdict

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(requested)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    return dev


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    # MPS has no peak-reset API; peak is tracked manually by MemoryTracker.


def current_memory_bytes(device: torch.device) -> int:
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device)
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    return 0


def peak_memory_bytes(device: torch.device) -> int | None:
    """Peak allocated bytes since the last reset. None when the backend cannot report it."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device)
    return None


class MemoryTracker:
    """Tracks peak memory in a device-agnostic way.

    On CUDA it uses the native peak counter. On MPS it samples
    `current_allocated_memory` at each `sample()` call, so callers must sample
    after forward and after backward. Numbers from MPS are indicative only.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.peak = 0
        reset_peak_memory(device)

    def sample(self) -> None:
        synchronize(self.device)
        if self.device.type == "cuda":
            self.peak = max(self.peak, peak_memory_bytes(self.device) or 0)
        else:
            self.peak = max(self.peak, current_memory_bytes(self.device))

    @property
    def peak_gib(self) -> float:
        return self.peak / 2**30


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    name = name.lower()
    table = {"fp32": torch.float32, "float32": torch.float32,
             "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
             "fp16": torch.float16, "float16": torch.float16}
    if name not in table:
        raise ValueError(f"Unknown dtype {name!r}")
    dtype = table[name]
    if dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16 requested but this CUDA device does not support it")
    return dtype


@dataclass
class HardwareInfo:
    device_type: str
    device_name: str
    torch_version: str
    python_version: str
    platform: str
    cuda_version: str | None
    total_memory_gib: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def hardware_info(device: torch.device) -> HardwareInfo:
    name, total, cuda = device.type, None, None
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        name, total, cuda = props.name, props.total_memory / 2**30, torch.version.cuda
    elif device.type == "mps":
        name = f"Apple Silicon ({platform.machine()})"
        total = torch.mps.recommended_max_memory() / 2**30
    return HardwareInfo(
        device_type=device.type, device_name=name, torch_version=torch.__version__,
        python_version=platform.python_version(), platform=platform.platform(),
        cuda_version=cuda, total_memory_gib=total,
    )
