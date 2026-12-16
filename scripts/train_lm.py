"""Pretrain a character-level language model from a YAML config. Pass run.resume=<last.pt> with the same run.run_id
to resume an interrupted run."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lcs.data.charlm import VOCAB_SIZE, load_split
from lcs.models.transformer import build_model
from lcs.training.checkpoints import load_checkpoint
from lcs.training.lm_trainer import LMTrainer
from lcs.utils.config import load_config, save_config
from lcs.utils.device import hardware_info, resolve_device, resolve_dtype
from lcs.utils.flops import keys_per_query, training_flops_per_char
from lcs.utils.logging import JsonlLogger, get_console_logger
from lcs.utils.reproducibility import seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    r, d = cfg["run"], cfg["data"]
    cfg["model"]["vocab_size"] = VOCAB_SIZE
    if cfg["model"]["max_seq_len"] < d["seq_len"]:
        raise ValueError("model.max_seq_len is smaller than data.seq_len")
    device = resolve_device(r["device"]); dtype = resolve_dtype(r["precision"], device)
    seed_everything(r["seed"])
    run_id = r.get("run_id") or f"{Path(d['dir']).name}_{time.strftime('%Y%m%d-%H%M%S')}_s{r['seed']}"
    run_dir = Path(r["results_dir"]) / run_id; run_dir.mkdir(parents=True, exist_ok=True)
    log = get_console_logger(log_file=run_dir / "run.log"); jl = JsonlLogger(run_dir / "metrics.jsonl", run_id)
    save_config(cfg, run_dir / "config.yaml")
    hw = hardware_info(device).to_dict()
    log.info("run %s device=%s dtype=%s hw=%s", run_id, device, dtype, hw)

    train, valid = load_split(d["dir"], "train"), load_split(d["dir"], "valid")
    if d.get("train_chars"):
        train = train[: d["train_chars"]]
    model = build_model(cfg["model"]).to(device)
    start_step, opt_state, best = 0, None, float("inf")
    if r.get("resume"):
        st = load_checkpoint(r["resume"], model, device=device)
        start_step, opt_state = st["step"], st["optimizer"]
        best = st["extra"].get("best_valid_bpc", best)
        log.info("resumed from %s at step %d (best valid bpc %.4f)", r["resume"], start_step, best)
    n_params = model.num_parameters()
    log.info("model parameters=%d (%.2fM); train %d chars, seq_len %d, batch %d", n_params, n_params / 1e6, len(train),
             d["seq_len"], cfg["train"]["batch_size"])
    # Analytic estimate (lcs.utils.flops); cumulative training FLOPs at any step = chars_seen x flops_per_char.
    keys = keys_per_query(model, d["seq_len"]); flops = training_flops_per_char(model, keys)
    log.info("estimated training FLOPs per character %.3e (%.1f keys per query)", flops, keys)
    jl.log({"event": "start", "hardware": hw, "dtype": str(dtype), "parameters": n_params, "start_step": start_step,
            "keys_per_query": keys, "flops_per_char": flops, "config": cfg})

    summary = LMTrainer(model, train, valid, cfg, device, dtype, run_dir, jl, log, start_step, opt_state, best).train()
    with (run_dir / "summary.json").open("w") as f:
        json.dump({"run_id": run_id, "dataset": Path(d["dir"]).name, "seed": r["seed"], "device": device.type,
                   "model_parameters": n_params, "seq_len": d["seq_len"], "hardware": hw, "keys_per_query": keys,
                   "flops_per_char": flops,
                   "training_flops": flops * summary["steps"] * cfg["train"]["batch_size"] * d["seq_len"], **summary}, f, indent=2)
    jl.close()


if __name__ == "__main__":
    main()
