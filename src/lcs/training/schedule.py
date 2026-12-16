"""Learning-rate schedule: linear warmup, then cosine decay to a fraction of the base rate."""
from __future__ import annotations

import math


def lr_at(step: int, base_lr: float, warmup: int, max_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    p = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))
