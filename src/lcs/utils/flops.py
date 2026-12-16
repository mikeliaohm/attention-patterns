"""Analytic estimates of FLOPs per character and of the average number of keys per query for each attention
pattern."""
from __future__ import annotations


def mean_causal_keys(seq_len: int) -> float:
    """Average number of keys per query under full causal attention over `seq_len` positions."""
    return (seq_len + 1) / 2


def mean_window_keys(seq_len: int, window: int) -> float:
    """Average keys per query under a causal sliding window: position i sees min(i + 1, window) keys."""
    w = min(window, seq_len)
    return w - w * (w - 1) / (2 * seq_len)


def mean_segment_keys(seq_len: int, segment: int, memory: int) -> float:
    """Average keys per query for Transformer-XL on an input that starts with empty memory: a query at offset p
    of the segment starting at s sees p + 1 keys in its segment and min(memory, s) in memory."""
    total = 0
    for s in range(0, seq_len, segment):
        n = min(segment, seq_len - s)
        total += n * (n + 1) // 2 + n * min(memory, s)
    return total / seq_len


def mean_strided_keys(seq_len: int, window: int, stride: int) -> float:
    """Average keys per query for the sliding window with global positions every `stride`: a global query sees its
    whole prefix; any other query its window plus the global positions before the window."""
    total = 0
    for i in range(seq_len):
        if i % stride == stride - 1:
            total += i + 1
        else:
            before = max(0, i - window + 1)                         # positions left of the window
            total += min(i + 1, window) + before // stride
    return total / seq_len


def keys_per_query(model, seq_len: int) -> float:
    """Average keys per query for `model` on inputs of `seq_len`."""
    cfg = model.cfg
    if cfg.segment_len is not None:
        local = mean_segment_keys(seq_len, cfg.segment_len, cfg.memory_len)
    elif cfg.global_stride is not None:
        local = mean_strided_keys(seq_len, cfg.window, cfg.global_stride)
    else:
        local = mean_causal_keys(seq_len) if cfg.window is None else mean_window_keys(seq_len, cfg.window)
    if cfg.full_layers is None:
        return local
    n_full = len(cfg.full_layers)                                      # hybrid(_xl): averaged over the layers
    return (n_full * mean_causal_keys(seq_len) + (cfg.n_layers - n_full) * local) / cfg.n_layers


def training_flops_per_char(model, keys_per_query: float) -> float:
    cfg = model.cfg
    non_embedding = model.num_parameters() - model.emb.weight.numel()
    return 6 * non_embedding + 12 * cfg.n_layers * cfg.d_model * keys_per_query
