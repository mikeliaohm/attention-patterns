"""Bits-per-character evaluation for character-level language models."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from lcs.data.charlm import eval_windows


@torch.no_grad()
def evaluate_bpc(model, data: torch.Tensor, seq_len: int, stride: int, device, batch_size: int = 64,
                 autocast_dtype: torch.dtype | None = None, max_chars: int | None = None,
                 context: int | None = None) -> dict:
    """Mean negative log2-likelihood per character over `data` (1-D uint8 tensor).

    Every character after the first is scored exactly once, by sliding a `seq_len` window with
    step `stride` and scoring only the last `stride` positions of each window (see eval_windows).
    Smaller strides give each character more context and cost proportionally more.

    `context` (stride <= context <= seq_len) caps what the model sees: the windows stay where
    `seq_len` puts them, but only the last `context` characters of each are fed to the model, so
    every scored character has between `context - stride` and `context - 1` characters of context.
    The first window then scores only its last `stride` targets (its earlier ones have less context
    than the cap), which makes the scored characters identical for every `context` at a given
    `seq_len` and `stride`, including context == seq_len.
    """
    if context is not None and not stride <= context <= seq_len:
        raise ValueError("need stride <= context <= seq_len")
    ctx = context or seq_len
    was_training = model.training
    model.eval()
    if max_chars is not None:
        data = data[:max_chars]
    data = data.to(device)
    wins = eval_windows(len(data), seq_len, stride)
    if context is not None:
        wins[0] = (0, stride)
    offsets = torch.arange(seq_len - ctx, seq_len + 1, device=device)
    pos = torch.arange(ctx, device=device)
    total_nll, total_n = 0.0, 0
    for i in range(0, len(wins), batch_size):
        chunk = wins[i:i + batch_size]
        start = torch.tensor([s for s, _ in chunk], device=device)
        n_score = torch.tensor([k for _, k in chunk], device=device)
        w = data[start[:, None] + offsets].long()
        x, y = w[:, :-1], w[:, 1:]
        with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None):
            logits = model(x).logits
        nll = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")   # [B, T] nats
        scored = pos[None, :] >= (ctx - n_score)[:, None]
        total_nll += float((nll * scored).sum(dtype=torch.float64))
        total_n += int(scored.sum())
    model.train(was_training)
    return {"bpc": total_nll / total_n / math.log(2), "n_chars": total_n, "seq_len": seq_len, "stride": stride,
            "context": ctx, "forward_tokens": len(wins) * ctx}
