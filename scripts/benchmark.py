"""Benchmark training-step (or forward-only) throughput and peak memory of one model config across input lengths.
Writes a JSON file under results/benchmarks/."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from lcs.models.transformer import build_model
from lcs.utils.config import load_config
from lcs.utils.flops import keys_per_query, training_flops_per_char
from lcs.utils.device import MemoryTracker, hardware_info, resolve_device, resolve_dtype, synchronize
from lcs.utils.logging import get_console_logger


def bench_one(cfg, device, dtype, T, bs, steps, warmup=3, forward_only=False):
    model = build_model({**cfg["model"], "max_seq_len": max(T, cfg["model"]["max_seq_len"])}).to(device)
    opt = None if forward_only else torch.optim.AdamW(model.parameters(), lr=1e-4)
    keys = keys_per_query(model, T); flops = training_flops_per_char(model, keys)
    if forward_only:      # the estimate is 3 x forward (6N + 12 L d K vs 2N + 4 L d K)
        model.eval(); flops /= 3
    tracker = MemoryTracker(device)
    x = torch.randint(0, cfg["model"]["vocab_size"], (bs, T), device=device)
    times = []
    for i in range(warmup + steps):
        synchronize(device); t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32), \
                torch.set_grad_enabled(not forward_only):
            logits = model(x).logits
            loss = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), x[:, 1:])
        tracker.sample()
        if not forward_only:
            opt.zero_grad(set_to_none=True); loss.backward(); tracker.sample(); opt.step()
        synchronize(device); dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
    m = sum(times) / len(times)
    return {"seq_len": T, "batch_size": bs, "step_s": m, "tokens_per_s": bs * T / m, "peak_mem_gib": tracker.peak_gib,
            "keys_per_query": keys, "flops_per_char": flops}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    ap.add_argument("--batch-size", type=int, default=16); ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--chars-per-step", type=int, default=None, help="overrides --batch-size: batch = chars // length")
    ap.add_argument("--forward-only", action="store_true",
                    help="time the no-grad forward pass (evaluation / prefill) instead of a training step")
    ap.add_argument("--device", default="auto"); ap.add_argument("--precision", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    device = resolve_device(a.device); dtype = resolve_dtype(a.precision or cfg["run"]["precision"], device)
    log = get_console_logger()
    hw = hardware_info(device).to_dict()
    rows = []
    for T in a.lengths:
        bs = max(1, a.chars_per_step // T) if a.chars_per_step else a.batch_size
        try:
            r = bench_one(cfg, device, dtype, T, bs, a.steps, forward_only=a.forward_only)
        except RuntimeError as e:  # OOM etc.
            r = {"seq_len": T, "batch_size": bs, "error": str(e)[:200]}
        rows.append(r); log.info("%s", r)
    out = Path("results/benchmarks"); out.mkdir(parents=True, exist_ok=True)
    mode = "forward" if a.forward_only else "train"
    path = out / f"{cfg['model']['type']}_{device.type}_{'forward_' if a.forward_only else ''}{time.strftime('%Y%m%d-%H%M%S')}.json"
    with path.open("w") as f:
        json.dump({"architecture": cfg["model"]["type"], "mode": mode, "model": cfg["model"], "device": device.type, "precision": str(dtype),
                   "hardware": hw, "indicative_only": device.type != "cuda", "rows": rows}, f, indent=2)
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
