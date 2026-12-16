"""Decoder-only Transformer (pre-LN, RoPE, tied embeddings) whose attention pattern is chosen per layer by
model.type. Supports full attention, sliding window, sliding window with strided global positions, Transformer-XL,
and the two hybrids."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from lcs.models.attention import (attend, attend_segments, attend_window, attend_window_global, attend_window_strided,
                                  causal_mask, combine_padding, window_mask)
from lcs.models.positional import RotaryEmbedding, apply_rope


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    n_layers: int = 6
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024
    dropout: float = 0.0
    attn_dropout: float | None = None    # dropout on attention probabilities; None = same as `dropout`
    attn_out_dropout: float = 0.0        # dropout on the attention block's output (works with every attention kernel)
    window: int | None = None            # sliding window size (None = full attention)
    segment_len: int | None = None       # Transformer-XL segment length (None = not Transformer-XL)
    memory_len: int = 0                  # Transformer-XL: positions before the segment each layer can attend to
    memory_grad: bool = False            # Transformer-XL: backpropagate through memory (control; outputs unchanged)
    global_attention: bool = False       # sliding window: honour forward's global_mask (Longformer-style global attention)
    global_stride: int | None = None     # sliding_window_global: every global_stride-th position is global
    full_layers: list[int] | None = None # hybrid: layers with full causal attention; the rest use the window
    tie_embeddings: bool = True
    max_seq_len: int = 2048              # guard only: RoPE has no position table
    attention_backend: str = "sdpa"      # sdpa | reference | flex (sliding window, Transformer-XL on CUDA)
    rope_base: float = 10000.0
    init_std: float = 0.02

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        d = dict(d)
        t = d.pop("type", "full_attention")
        if t == "full_attention":
            d["window"] = d["segment_len"] = d["global_stride"] = None
        elif t == "sliding_window":
            d["segment_len"] = d["global_stride"] = None
            if not d.get("window") or d["window"] < 1:
                raise ValueError("model.type=sliding_window needs model.window >= 1")
        elif t == "sliding_window_global":
            d["segment_len"] = None
            if not d.get("window") or d["window"] < 1 or not d.get("global_stride") or d["global_stride"] < 2:
                raise ValueError("model.type=sliding_window_global needs model.window >= 1 and model.global_stride >= 2")
        elif t == "hybrid":
            d["segment_len"] = d["global_stride"] = None
            if not d.get("window") or d["window"] < 1:
                raise ValueError("model.type=hybrid needs model.window >= 1")
        elif t in ("transformer_xl", "hybrid_xl"):
            d["window"] = d["global_stride"] = None
            if not d.get("segment_len") or d["segment_len"] < 1 or d.get("memory_len", 0) < 0:
                raise ValueError(f"model.type={t} needs model.segment_len >= 1 and model.memory_len >= 0")
        else:
            raise ValueError(f"model.type={t!r} is not supported "
                             "(full_attention | sliding_window | sliding_window_global | hybrid | transformer_xl | hybrid_xl)")
        if t in ("hybrid", "hybrid_xl"):
            n = d.get("n_layers", cls.n_layers)
            full = d.get("full_layers")
            if not full or any(not 0 <= i < n for i in full) or len(set(full)) != len(full):
                raise ValueError(f"model.type={t} needs model.full_layers: distinct layer indices in 0..{n - 1}")
            d["full_layers"] = sorted(full)
        else:
            d["full_layers"] = None
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class ModelOutput:
    logits: torch.Tensor
    attention_diagnostics: dict[str, Any] = field(default_factory=dict)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer: int = 0):
        super().__init__()
        self.cfg = cfg
        self.full = cfg.full_layers is not None and layer in cfg.full_layers     # hybrid(_xl): this layer attends fully
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_drop = nn.Dropout(cfg.attn_out_dropout) if cfg.attn_out_dropout > 0 else nn.Identity()

    def forward(self, x, cos, sin, mask, return_probs=False, global_mask=None):
        B, T, D = x.shape
        H, hd = self.cfg.n_heads, self.cfg.head_dim
        q, k, v = self.qkv(x).split(D, dim=-1)
        q = apply_rope(q.view(B, T, H, hd).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, H, hd).transpose(1, 2), cos, sin)
        v = v.view(B, T, H, hd).transpose(1, 2)
        cfg = self.cfg
        p = (cfg.dropout if cfg.attn_dropout is None else cfg.attn_dropout) if self.training else 0.0
        if self.full:
            backend = "sdpa" if cfg.attention_backend == "flex" else cfg.attention_backend
            out, probs = attend(q, k, v, None, backend=backend, dropout_p=p, return_probs=return_probs)
        elif cfg.segment_len is not None:
            out, probs = attend_segments(q, k, v, cfg.segment_len, cfg.memory_len, cfg.attention_backend, p, return_probs,
                                         cfg.memory_grad)
        elif cfg.global_stride is not None and mask is None:
            out, probs = attend_window_strided(q, k, v, cfg.window, cfg.global_stride, cfg.attention_backend, p, return_probs)
        elif cfg.window is not None and mask is None and global_mask is not None:
            out, probs = attend_window_global(q, k, v, cfg.window, global_mask, cfg.attention_backend, p, return_probs)
        elif cfg.window is not None and mask is None:
            out, probs = attend_window(q, k, v, cfg.window, cfg.attention_backend, p, return_probs)
        else:   # full attention, or a padded batch whose mask already carries the window
            backend = "sdpa" if cfg.attention_backend == "flex" else cfg.attention_backend
            out, probs = attend(q, k, v, mask, backend=backend, dropout_p=p, return_probs=return_probs)
        return self.out_drop(self.proj(out.transpose(1, 2).reshape(B, T, D))), probs


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer: int = 0):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg, layer)
        self.mlp = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_ff), nn.GELU(), nn.Linear(cfg.d_ff, cfg.d_model),
                                 nn.Dropout(cfg.dropout))

    def forward(self, x, cos, sin, mask, return_probs=False, global_mask=None):
        a, probs = self.attn(self.ln1(x), cos, sin, mask, return_probs=return_probs, global_mask=global_mask)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, probs


class DecoderModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_base)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.emb.weight
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=self.cfg.init_std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=self.cfg.init_std)

    def num_parameters(self, trainable_only: bool = True) -> int:
        seen, n = set(), 0
        for p in self.parameters():
            if (p.requires_grad or not trainable_only) and id(p) not in seen:
                seen.add(id(p)); n += p.numel()
        return n

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None, return_attention: bool = False,
                global_mask: torch.Tensor | None = None) -> ModelOutput:
        B, T = input_ids.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {T} exceeds configured max_seq_len={self.cfg.max_seq_len}")
        if attention_mask is not None and self.cfg.segment_len is not None:
            raise ValueError("model.type=transformer_xl / hybrid_xl does not support padded batches (attention_mask)")
        if attention_mask is not None and self.cfg.full_layers is not None:
            raise ValueError("model.type=hybrid does not support padded batches (attention_mask)")
        if attention_mask is not None and self.cfg.global_stride is not None:
            raise ValueError("model.type=sliding_window_global does not support padded batches (attention_mask)")
        if not (self.cfg.global_attention and self.cfg.window is not None):
            global_mask = None
        elif global_mask is not None:
            if attention_mask is not None:
                raise ValueError("global_mask with a padded batch (attention_mask) is not supported")
            global_mask = global_mask[:, :T].to(device=input_ids.device, dtype=torch.bool)
        device = input_ids.device
        if position_ids is None:
            if attention_mask is None:
                position_ids = torch.arange(T, device=device)[None].expand(B, T)
            else:  # left/right padding: positions count real tokens only
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        cos, sin = self.rope.cos_sin(position_ids)
        # None = pure causal (lets SDPA use is_causal); otherwise causal & key padding, bool [B,1,T,T]
        if attention_mask is None:
            mask = None
        else:
            base = causal_mask(T, device) if self.cfg.window is None else window_mask(T, self.cfg.window, device)
            mask = combine_padding(base, attention_mask)

        x = self.drop(self.emb(input_ids))
        probs_all = []
        for blk in self.blocks:
            x, probs = blk(x, cos, sin, mask, return_probs=return_attention, global_mask=global_mask)
            if return_attention:
                probs_all.append(probs)
        logits = self.head(self.ln_f(x))
        diag = {"attention_probs": probs_all, "position_ids": position_ids} if return_attention else {}
        return ModelOutput(logits=logits, attention_diagnostics=diag)


def build_model(model_cfg: dict | ModelConfig) -> DecoderModel:
    cfg = model_cfg if isinstance(model_cfg, ModelConfig) else ModelConfig.from_dict(model_cfg)
    return DecoderModel(cfg)
