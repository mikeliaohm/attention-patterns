"""LoRA adapters on the attention projections of a DecoderModel."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

TARGETS = ("qkv", "proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.t().to(x.dtype)) @ self.B.t().to(x.dtype) * self.scale


def add_lora(model: nn.Module, rank: int = 16, alpha: float = 32.0, targets: tuple[str, ...] | list[str] = TARGETS) -> nn.Module:
    """Freeze `model` and add a LoRA adapter to each target layer of every block, in place. Load the base
    weights first: the wrapped layers keep them under `<layer>.base`."""
    unknown = set(targets) - set(TARGETS)
    if unknown or not targets:
        raise ValueError(f"lora.targets must be a non-empty subset of {TARGETS}, got {list(targets)}")
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model.blocks:
        for name in targets:
            layer = getattr(blk.attn, name)
            if isinstance(layer, LoRALinear):
                raise ValueError("model already has LoRA adapters")
            setattr(blk.attn, name, LoRALinear(layer, rank, alpha).to(layer.weight.device))
    return model


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """The adapter weights only."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    wanted = {k for k in model.state_dict() if k.endswith((".A", ".B"))}
    if unexpected or wanted - set(state):
        raise ValueError(f"adapter does not match the model: unexpected {unexpected}, missing {sorted(wanted - set(state))}")
