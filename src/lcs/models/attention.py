"""Causal self-attention kernels for the attention patterns: full, sliding window, sliding window with global
positions, and Transformer-XL segments with memory."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def causal_mask(T: int, device) -> torch.Tensor:
    """[T, T] bool. Query i may attend key j if j <= i."""
    i = torch.arange(T, device=device)
    return i[None, :] <= i[:, None]


def window_mask(T: int, window: int, device) -> torch.Tensor:
    """[T, T] bool. Causal window of total size `window`, the query's own position included: 0 <= i - j < window."""
    i = torch.arange(T, device=device)
    d = i[:, None] - i[None, :]
    return (d >= 0) & (d < window)


def combine_padding(mask: torch.Tensor, key_padding: torch.Tensor | None) -> torch.Tensor:
    """mask [T,T] or [B,1,T,T]; key_padding [B,T] bool (True = real token)."""
    if key_padding is None:
        return mask
    if mask.dim() == 2:
        mask = mask[None, None]
    return mask & key_padding[:, None, None, :]


def safe_mask(mask: torch.Tensor) -> torch.Tensor:
    """Ensure every query row has at least one True by enabling the diagonal where a row is empty."""
    if mask.dim() == 2:
        mask = mask[None, None]
    empty = ~mask.any(dim=-1, keepdim=True)  # [B,1,T,1]
    if not empty.any():
        return mask
    Tq, Tk = mask.shape[-2:]
    eye = torch.eye(Tq, Tk, dtype=torch.bool, device=mask.device)[None, None]
    return mask | (empty & eye)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
           backend: str = "sdpa", dropout_p: float = 0.0,
           return_probs: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """q, k, v [B,H,T,d]. mask None = causal. Returns (out [B,H,T,d], probs or None)."""
    if return_probs:
        backend = "reference"
    if backend == "sdpa":
        if mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout_p)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask(mask), dropout_p=dropout_p)
        return out, None
    if backend == "reference":
        if mask is None:
            mask = causal_mask(q.shape[-2], q.device)
        scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        scores = scores.masked_fill(~safe_mask(mask), float("-inf"))
        probs = scores.softmax(dim=-1)
        if dropout_p > 0:
            probs = F.dropout(probs, p=dropout_p)
        return probs.to(v.dtype) @ v, probs
    raise ValueError(f"unknown attention backend {backend!r}")


def segment_memory_mask(T: int, segment: int, memory: int, device) -> torch.Tensor:
    """[T, 2T] bool for `attend_segments`. Key columns 0..T-1 are the memory copies of positions 0..T-1 and
    columns T..2T-1 the live copies. Query i, whose segment starts at s = (i // segment) * segment, may attend
    memory copy j if s - memory <= j < s, and live copy j if s <= j <= i."""
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    start = (i // segment) * segment
    return torch.cat([(j >= start - memory) & (j < start), (j >= start) & (j <= i)], dim=1)


_flex_fn = None
_flex_masks: dict = {}
_block_mask_fn = None


def _init_flex() -> None:
    global _flex_fn, _block_mask_fn
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    if _flex_fn is None:
        _flex_fn = torch.compile(flex_attention)
        # Compiled, the builder works block by block; eager, it evaluates mask_mod on the full [Tq, Tk] grid
        # (about 20 GiB for Transformer-XL at T = 32768). Both give the same block mask.
        _block_mask_fn = torch.compile(create_block_mask)


def _flex(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key: tuple, mask_mod) -> torch.Tensor:
    """FlexAttention with the block mask for `mask_mod` cached under `key` (plus the lengths and the device)."""
    _init_flex()
    Tq, Tk = q.shape[-2], k.shape[-2]
    key = (*key, Tq, Tk, str(q.device))
    if key not in _flex_masks:
        _flex_masks[key] = _block_mask_fn(mask_mod, None, None, Tq, Tk, device=q.device)
    return _flex_fn(q, k, v, block_mask=_flex_masks[key])


def _flex_window(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor:
    def band(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (q_idx - kv_idx < window)
    return _flex(q, k, v, ("window", window), band)


def attend_window(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, backend: str = "flex",
                  dropout_p: float = 0.0, return_probs: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Causal sliding-window attention. q, k, v [B,H,T,d]. Returns (out, probs or None)."""
    T = q.shape[-2]
    dense = "sdpa" if backend == "flex" else backend
    if T <= window:                                   # the window covers the input: exactly full attention
        return attend(q, k, v, None, dense, dropout_p, return_probs)
    if backend == "flex" and q.is_cuda and not return_probs:
        if dropout_p > 0:
            raise ValueError("FlexAttention has no attention dropout; set model.attn_dropout to 0")
        return _flex_window(q, k, v, window), None
    return attend(q, k, v, window_mask(T, window, q.device), dense, dropout_p, return_probs)


def window_global_mask(T: int, window: int, global_mask: torch.Tensor) -> torch.Tensor:
    """[B, 1, T, T] bool for `attend_window_global`: the causal window, plus every earlier key for a global query and
    every global key for a later query."""
    g = global_mask
    causal = causal_mask(T, g.device)
    return (window_mask(T, window, g.device) | (causal & (g[:, :, None] | g[:, None, :])))[:, None]


_global_cache: list = [None, None]          # (global_mask tensor, block mask): the layers of one forward share it


def attend_window_global(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, global_mask: torch.Tensor,
                         backend: str = "flex", dropout_p: float = 0.0, return_probs: bool = False
                         ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Causal sliding window plus global attention at the positions marked in `global_mask` [B, T]."""
    T = q.shape[-2]
    dense = "sdpa" if backend == "flex" else backend
    if T <= window:
        return attend(q, k, v, None, dense, dropout_p, return_probs)
    if backend == "flex" and q.is_cuda and not return_probs:
        if dropout_p > 0:
            raise ValueError("FlexAttention has no attention dropout; set model.attn_dropout to 0")
        from torch.nn.attention.flex_attention import create_block_mask
        _init_flex()
        if _global_cache[0] is not global_mask:     # built once per forward, eagerly: the mask changes every batch
            g = global_mask

            def mask_mod(b, h, q_idx, kv_idx):
                return (kv_idx <= q_idx) & ((q_idx - kv_idx < window) | g[b, q_idx] | g[b, kv_idx])
            _global_cache[:] = [global_mask, create_block_mask(mask_mod, g.shape[0], None, T, T, device=q.device)]
        return _flex_fn(q, k, v, block_mask=_global_cache[1]), None
    return attend(q, k, v, window_global_mask(T, window, global_mask), dense, dropout_p, return_probs)


def strided_global(T: int, stride: int, device) -> torch.Tensor:
    """[T] bool: the global positions of `attend_window_strided`, p % stride == stride - 1."""
    return torch.arange(T, device=device) % stride == stride - 1


def _strided_split(q, k, v, window: int, stride: int, use_flex: bool) -> torch.Tensor:
    """`attend_window_strided` without forming the [T, T] mask. Non-global queries attend to
    [the local window without its global positions | every global key up to the query], the global keys held
    again in a short block after the sequence, padded to a multiple of 128 so FlexAttention keeps the window's
    block sparsity. Global queries are computed densely over their causal prefix and written over their rows."""
    T = q.shape[-2]
    pos = torch.arange(stride - 1, T, stride, device=q.device)               # global positions
    G = len(pos)
    pad = -(-G // 128) * 128
    kg, vg = k[..., pos, :], v[..., pos, :]
    if pad > G:
        zeros = k.new_zeros(*k.shape[:-2], pad - G, k.shape[-1])
        kg, vg = torch.cat([kg, zeros], dim=-2), torch.cat([vg, zeros], dim=-2)
    k2, v2 = torch.cat([k, kg], dim=-2), torch.cat([v, vg], dim=-2)
    if use_flex:
        def mask_mod(b, h, q_idx, kv_idx):
            local = (kv_idx < T) & (kv_idx <= q_idx) & (q_idx - kv_idx < window) & (kv_idx % stride != stride - 1)
            g = kv_idx - T
            return local | ((g >= 0) & (g < G) & (g * stride + stride - 1 <= q_idx))
        out = _flex(q, k2, v2, ("strided", window, stride, G), mask_mod)
    else:
        i = torch.arange(T, device=q.device)[:, None]
        j = torch.arange(T, device=q.device)[None, :]
        local = (j <= i) & (i - j < window) & (j % stride != stride - 1)
        gj = torch.arange(pad, device=q.device)[None, :]
        glob = (gj < G) & (gj * stride + stride - 1 <= i)
        out, _ = attend(q, k2, v2, torch.cat([local, glob], dim=1), "reference")
    if G:
        rows = (torch.arange(T, device=q.device)[None, :] <= pos[:, None])             # [G, T] causal prefix
        og, _ = attend(q[..., pos, :], k, v, rows, "sdpa" if use_flex else "reference")
        out = out.index_copy(-2, pos, og.to(out.dtype))
    return out


def attend_window_strided(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, stride: int,
                          backend: str = "flex", dropout_p: float = 0.0, return_probs: bool = False
                          ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Causal sliding window plus global attention at every position p with p % stride == stride - 1."""
    T = q.shape[-2]
    dense = "sdpa" if backend == "flex" else backend
    if T <= window:
        return attend(q, k, v, None, dense, dropout_p, return_probs)
    if backend == "flex" and q.is_cuda and not return_probs:
        if dropout_p > 0:
            raise ValueError("FlexAttention has no attention dropout; set model.attn_dropout to 0")
        return _strided_split(q, k, v, window, stride, use_flex=True), None
    mask = window_global_mask(T, window, strided_global(T, stride, q.device)[None])
    return attend(q, k, v, mask, dense, dropout_p, return_probs)


def attend_segments(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, segment: int, memory: int, backend: str = "flex",
                    dropout_p: float = 0.0, return_probs: bool = False, memory_grad: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Transformer-XL attention over an input that starts with empty memory. q, k, v [B,H,T,d].

    Processing the segments one after another, each attending to its own causal prefix and to the cached
    keys and values of the last `memory` positions, gives every query a fixed key set that depends only on
    its position. So the whole input is done in one pass: the keys and values are concatenated as
    [detached copy, live copy] ([B,H,2T,d]) and `segment_memory_mask` routes each query to the detached copy
    for positions before its segment and to the live copy inside it. Outputs and gradients equal the
    segment-by-segment loop; gradients never flow into the memory. Returned probs are [B,H,T,2T].
    `memory_grad=True` keeps the memory copy attached: the same outputs, with gradients flowing through memory
    as if the whole input were one segment with this attention pattern (a control, not Transformer-XL training).
    """
    T = q.shape[-2]
    dense = "sdpa" if backend == "flex" else backend
    if T <= segment:                                  # one segment, nothing in memory: exactly full attention
        return attend(q, k, v, None, dense, dropout_p, return_probs)
    k2 = torch.cat([k if memory_grad else k.detach(), k], dim=-2)
    v2 = torch.cat([v if memory_grad else v.detach(), v], dim=-2)
    if backend == "flex" and q.is_cuda and not return_probs:
        if dropout_p > 0:
            raise ValueError("FlexAttention has no attention dropout; set model.attn_dropout to 0")

        def mask_mod(b, h, q_idx, kv_idx):
            start = (q_idx // segment) * segment
            live = kv_idx - T
            return ((kv_idx < T) & (kv_idx >= start - memory) & (kv_idx < start)) | ((live >= start) & (live <= q_idx))
        return _flex(q, k2, v2, ("segments", segment, memory), mask_mod), None
    return attend(q, k2, v2, segment_memory_mask(T, segment, memory, q.device), dense, dropout_p, return_probs)
