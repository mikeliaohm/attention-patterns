"""Score a pretrained, LoRA-adapted or fully fine-tuned checkpoint on the needle-in-a-haystack recall benchmark.
Writes one row per task, layout, shots and distance to results/<run>/eval/."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from lcs.data.charlm import load_split
from lcs.evaluation.recall import run_benchmark
from lcs.training.checkpoints import load_model
from lcs.utils.config import load_config
from lcs.utils.device import MemoryTracker, resolve_device, resolve_dtype


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("benchmark", help="benchmark config, e.g. configs/recall_enwik8.yaml")
    ap.add_argument("overrides", nargs="*", help="benchmark keys as key=value, e.g. samples=50")
    ap.add_argument("--device", default=None, help="default: run.device from the run config")
    ap.add_argument("--batch-tokens", type=int, default=32768, help="tokens per forward pass")
    ap.add_argument("--tag", default=None, help="suffix for the result file, for runs with overrides")
    a = ap.parse_args()
    bench = load_config(a.benchmark, a.overrides)
    model, state = load_model(a.checkpoint)
    cfg = state["config"]
    if Path(cfg["data"]["dir"]).name != Path(bench["data_dir"]).name:
        raise SystemExit(f"checkpoint was trained on {cfg['data']['dir']}, the benchmark uses {bench['data_dir']}")
    device = resolve_device(a.device or cfg["run"]["device"])
    dtype = resolve_dtype(cfg["run"]["precision"], device) if device.type == "cuda" else torch.float32
    model.to(device)
    data = load_split(bench["data_dir"], bench["split"]).numpy().tobytes()

    tracker = MemoryTracker(device); t0 = time.perf_counter()
    res = run_benchmark(model, data, bench, device, autocast_dtype=dtype if dtype != torch.float32 else None,
                        max_seq_len=cfg["model"]["max_seq_len"], batch_tokens=a.batch_tokens,
                        log=lambda row: print(json.dumps(row), flush=True))
    tracker.sample()
    for cell in res["skipped"]:
        print(f"skipped: {json.dumps(cell)}")
    payload = {"checkpoint": a.checkpoint, "step": state["step"], "model_type": cfg["model"].get("type", "full_attention"),
               "base_checkpoint": state.get("base_checkpoint"), "lora_config": state.get("lora_config"),
               "benchmark": bench, "device": device.type, "wall_clock_s": time.perf_counter() - t0,
               "peak_mem_gib": tracker.peak_gib, **res}
    out = Path(a.checkpoint).parent / "eval"; out.mkdir(exist_ok=True)
    path = out / (f"recall_{bench['name']}" + (f"_{a.tag}" if a.tag else "") + ".json")
    with path.open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
