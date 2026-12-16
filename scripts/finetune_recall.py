"""Fine-tune a language-model checkpoint on the recall tasks, with a LoRA adapter or in full. Writes the adapter or
fine-tuned model and its logs under results/<run_id>/."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from lcs.data.charlm import load_split
from lcs.evaluation.lm import evaluate_bpc
from lcs.evaluation.recall import run_benchmark, training_crop
from lcs.models.lora import add_lora, lora_state_dict
from lcs.training.checkpoints import load_model
from lcs.training.schedule import lr_at
from lcs.utils.config import load_config, save_config
from lcs.utils.device import MemoryTracker, hardware_info, resolve_device, resolve_dtype, synchronize
from lcs.utils.logging import JsonlLogger, get_console_logger
from lcs.utils.reproducibility import seed_everything


def save_tuned(run_dir: Path, model, step: int, cfg: dict, base: dict, full: bool) -> None:
    """adapter.pt holds the adapter only; finetuned.pt is an ordinary checkpoint under the base run's config."""
    path = run_dir / ("finetuned.pt" if full else "adapter.pt")
    if full:
        state = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": base, "finetune_config": cfg}
    else:
        state = {"lora": lora_state_dict(model), "lora_config": cfg["lora"], "config": cfg}
    tmp = path.with_suffix(".pt.tmp")
    torch.save({**state, "base_checkpoint": cfg["base_checkpoint"], "step": step}, tmp)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    r, k, t, ev = cfg["run"], cfg["task"], cfg["train"], cfg["eval"]
    t["lr"] = float(t["lr"])                                    # YAML reads 1e-4 (no decimal point) as a string
    if not cfg.get("base_checkpoint"):
        raise SystemExit("set base_checkpoint=<path to best.pt>")
    full = cfg.get("finetune", {}).get("mode", "lora") == "full"
    if not full and cfg.get("finetune", {}).get("mode", "lora") != "lora":
        raise SystemExit("finetune.mode must be lora or full")
    model, state = load_model(cfg["base_checkpoint"], cfg.get("model"))
    base = state["config"]
    if Path(base["data"]["dir"]).name != Path(k["data_dir"]).name:
        raise SystemExit(f"checkpoint was trained on {base['data']['dir']}, the task uses {k['data_dir']}")
    if k["seq_len"] > base["model"]["max_seq_len"]:
        raise SystemExit("task.seq_len is longer than the model accepts")
    device = resolve_device(r["device"]); dtype = resolve_dtype(r["precision"], device)
    autocast = dtype if dtype != torch.float32 and device.type == "cuda" else None
    seed_everything(r["seed"])
    run_id = r.get("run_id") or f"{Path(cfg['base_checkpoint']).parent.name}_{'full' if full else 'lora'}"
    run_dir = Path(r["results_dir"]) / run_id; run_dir.mkdir(parents=True, exist_ok=True)
    log = get_console_logger(log_file=run_dir / "run.log"); jl = JsonlLogger(run_dir / "metrics.jsonl", run_id)
    save_config(cfg, run_dir / "config.yaml")

    if not full:
        add_lora(model, **cfg["lora"])
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    n_train, n_all = sum(p.numel() for p in params), model.num_parameters(trainable_only=False)
    log.info("run %s base %s (%s) device=%s; trainable %d of %d parameters (%.2f %%)", run_id, cfg["base_checkpoint"],
             base["model"].get("type", "full_attention"), device, n_train, n_all, 100 * n_train / n_all)
    jl.log({"event": "start", "hardware": hardware_info(device).to_dict(), "trainable_parameters": n_train,
            "parameters": n_all, "config": cfg})
    opt = torch.optim.AdamW(params, lr=t["lr"], betas=(0.9, 0.95), weight_decay=t["weight_decay"])

    plain = k.get("charset", "bytes") == "plain"
    train = load_split(k["data_dir"], "train").numpy().tobytes()
    valid_t = load_split(k["data_dir"], ev.get("split", "valid"))
    valid = valid_t.numpy().tobytes()
    bench = {"seed": r["seed"], "tasks": k["tasks"], "n_facts": k.get("n_facts", 2), "charset": k.get("charset", "bytes"),
             "samples": ev["samples"], "shots": ev["shots"], "distances": ev["distances"], "layouts": ev["layouts"]}
    rng = random.Random(r["seed"])
    L, B, accum = k["seq_len"], t["batch_size"], t.get("grad_accum", 1)
    if B % accum:
        raise SystemExit("train.batch_size must be divisible by train.grad_accum")

    def evaluate(step: int) -> dict:
        res = run_benchmark(model, valid, bench, device, autocast, base["model"]["max_seq_len"], log=lambda row: None)
        for row in res["rows"]:
            jl.log({"event": "recall", "step": step, **row})
        by_task = {}
        for task in k["tasks"]:
            rows = [x for x in res["rows"] if x["task"] == task]
            by_task[task] = sum(x["em"] for x in rows) / max(1, len(rows))
            log.info("recall step %d %-13s em by distance: %s", step, task,
                     "  ".join(f"{x['distance']}:{100 * x['em']:.0f}/{100 * x['control_em']:.0f}" for x in rows))
        lm = evaluate_bpc(model, valid_t, L, ev.get("lm_stride", 1024), device, batch_size=max(1, 32768 // L),
                          autocast_dtype=autocast, max_chars=ev.get("lm_chars", 200_000))
        jl.log({"event": "valid_lm", "step": step, **lm})
        log.info("recall step %d mean em %s; valid lm bpc %.4f", step, {a: round(b, 3) for a, b in by_task.items()}, lm["bpc"])
        return {"mean_em": by_task, "valid_lm_bpc": lm["bpc"]}

    first = evaluate(0)
    model.train()
    tracker = MemoryTracker(device); t_start = time.perf_counter(); step_times = []
    last = first
    for step in range(1, t["max_steps"] + 1):
        lr = lr_at(step - 1, t["lr"], t["warmup_steps"], t["max_steps"], t.get("min_lr_ratio", 0.1))
        for g in opt.param_groups:
            g["lr"] = lr
        crops = [training_crop(train, rng, L + 1, k["tasks"], k["pairs"], k.get("min_gap", 16), k.get("n_facts", 2), plain,
                               with_queries=True)
                 for _ in range(B)]
        seq = torch.tensor([list(s) for s, _, _ in crops], dtype=torch.long, device=device)
        scored = torch.zeros(B, L, dtype=torch.bool, device=device)        # target t is predicted at index t - 1
        glob = torch.zeros(B, L, dtype=torch.bool, device=device)         # query positions; used only with global attention
        for i, (_, spans, queries) in enumerate(crops):
            for s0, s1 in spans:
                scored[i, s0 - 1:s1 - 1] = True
            for q0, q1 in queries:
                glob[i, q0:q1] = True
        timed = step % t["log_every"] == 0 or step == 1
        if timed:
            synchronize(device); t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        ans_sum, lm_sum, n_ans = 0.0, 0.0, int(scored.sum())
        for xb, mb, gb in zip(seq.chunk(accum), scored.chunk(accum), glob.chunk(accum)):
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast is not None):
                logits = model(xb[:, :-1], global_mask=gb).logits
            nll = F.cross_entropy(logits.float().transpose(1, 2), xb[:, 1:], reduction="none")
            ans, lm = (nll * mb).sum() / n_ans, nll.sum() / (B * L)
            (ans + t["lm_weight"] * lm).backward()
            ans_sum += float(ans.detach()); lm_sum += float(lm.detach())
        gnorm = torch.nn.utils.clip_grad_norm_(params, t["grad_clip"], foreach=False)
        opt.step()
        if timed:
            tracker.sample(); dt = time.perf_counter() - t0; step_times.append(dt)
            if not math.isfinite(ans_sum + lm_sum):
                raise RuntimeError(f"non-finite loss at step {step}")
            rec = {"event": "train", "step": step, "answer_bpc": ans_sum / math.log(2), "lm_bpc": lm_sum / math.log(2), "lr": lr,
                   "grad_norm": float(gnorm), "step_time_s": dt, "chars_per_s": B * L / dt, "peak_mem_gib": tracker.peak_gib}
            jl.log(rec)
            log.info("step %d answer bpc %.3f lm bpc %.3f lr %.2e gnorm %.2f %.0f char/s mem %.2fGiB", step, rec["answer_bpc"],
                     rec["lm_bpc"], lr, rec["grad_norm"], rec["chars_per_s"], rec["peak_mem_gib"])
        if step % t["eval_every"] == 0 or step == t["max_steps"]:
            last = evaluate(step)
            model.train()
            save_tuned(run_dir, model, step, cfg, base, full)
    warm = step_times[len(step_times) // 4:] or [float("nan")]
    summary = {"run_id": run_id, "base_checkpoint": cfg["base_checkpoint"], "model_type": base["model"].get("type", "full_attention"),
               "mode": "full" if full else "lora", "model_overrides": cfg.get("model") or {},
               "steps": t["max_steps"], "trainable_parameters": n_train, "parameters": n_all,
               "wall_clock_s": time.perf_counter() - t_start, "mean_step_s": sum(warm) / len(warm),
               "peak_mem_gib": tracker.peak_gib, "before": first, "after": last}
    jl.log({"event": "train_end", **summary}); log.info("%s", summary)
    with (run_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    jl.close()


if __name__ == "__main__":
    main()
