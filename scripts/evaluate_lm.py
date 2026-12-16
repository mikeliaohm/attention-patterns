"""Evaluate a checkpoint's bits per character on a full data split. With --contexts, also measure BPC as the context
given to the model is capped at each length."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from lcs.data.charlm import load_split
from lcs.evaluation.lm import evaluate_bpc
from lcs.models.transformer import build_model
from lcs.utils.device import MemoryTracker, resolve_device, resolve_dtype, synchronize

BATCH_TOKENS = 32768   # default tokens per forward pass, the same at every context length


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--stride", type=int, default=None, help="default: data.eval_stride from the run config")
    ap.add_argument("--seq-len", type=int, default=None, help="default: data.seq_len from the run config")
    ap.add_argument("--batch-size", type=int, default=None, help=f"windows per batch; default: {BATCH_TOKENS} tokens per batch")
    ap.add_argument("--contexts", type=int, nargs="+", default=None, help="cap the model's input at each of these lengths")
    ap.add_argument("--max-chars", type=int, default=None, help="evaluate only the first N characters of the split")
    a = ap.parse_args()
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    device = resolve_device(cfg["run"]["device"]); dtype = resolve_dtype(cfg["run"]["precision"], device)
    model = build_model(cfg["model"]); model.load_state_dict(state["model"]); model.to(device)
    seq_len = a.seq_len or cfg["data"]["seq_len"]
    stride = a.stride or cfg["data"].get("eval_stride", seq_len)
    data = load_split(cfg["data"]["dir"], a.split)
    meta = {"split": a.split, "checkpoint": a.checkpoint, "step": state["step"]}

    def run(context: int | None) -> dict:
        bs = a.batch_size or max(1, BATCH_TOKENS // (context or seq_len))
        tracker = MemoryTracker(device); synchronize(device); t0 = time.perf_counter()
        res = evaluate_bpc(model, data, seq_len, stride, device, batch_size=bs, max_chars=a.max_chars, context=context,
                           autocast_dtype=dtype if dtype != torch.float32 else None)
        tracker.sample(); dt = time.perf_counter() - t0
        res.update({"batch_size": bs, "wall_clock_s": dt, "forward_tokens_per_s": res["forward_tokens"] / dt,
                    "scored_chars_per_s": res["n_chars"] / dt, "peak_mem_gib": tracker.peak_gib})
        print(json.dumps(res), flush=True)
        return res

    out = Path(a.checkpoint).parent / "eval"; out.mkdir(exist_ok=True)
    name = f"{a.split}_T{seq_len}_s{stride}" + (f"_n{a.max_chars}" if a.max_chars else "")
    if a.contexts:
        payload, name = {**meta, "rows": [run(c) for c in sorted(a.contexts)]}, name + "_contexts"
    else:
        payload = {**run(None), **meta}
    with (out / f"{name}.json").open("w") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
