"""Training loop for character-level language modeling, with the loss on every position and BPC as the metric."""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from lcs.data.charlm import RandomCropSampler
from lcs.evaluation.lm import evaluate_bpc
from lcs.training.checkpoints import save_checkpoint
from lcs.training.schedule import lr_at
from lcs.utils.device import MemoryTracker, synchronize


class LMTrainer:
    def __init__(self, model, train_data: torch.Tensor, valid_data: torch.Tensor, cfg: dict, device, dtype,
                 run_dir: Path, jl, log, start_step: int = 0, optimizer_state: dict | None = None,
                 best_bpc: float = float("inf")):
        self.model, self.cfg, self.device, self.dtype = model, cfg, device, dtype
        self.run_dir, self.jl, self.log = run_dir, jl, log
        self.valid, self.start_step, self.best_bpc = valid_data, start_step, best_bpc
        t = cfg["train"]
        decay = [p for p in model.parameters() if p.dim() >= 2]
        no_decay = [p for p in model.parameters() if p.dim() < 2]
        self.opt = torch.optim.AdamW([{"params": decay, "weight_decay": t["weight_decay"]},
                                      {"params": no_decay, "weight_decay": 0.0}], lr=t["lr"], betas=(0.9, 0.95))
        if optimizer_state is not None:
            self.opt.load_state_dict(optimizer_state)
        # Seeded by the start step so a resumed run does not replay the batches it already saw.
        self.sampler = RandomCropSampler(train_data.to(device), cfg["data"]["seq_len"], t["batch_size"],
                                         seed=cfg["run"]["seed"] + start_step)
        self.autocast = dtype if dtype != torch.float32 else None
        # train.batch_size is the optimizer batch. grad_accum splits it into that many forward/backward
        # passes to cap memory; the crops drawn are the same for every grad_accum.
        self.accum = t.get("grad_accum", 1)
        if t["batch_size"] % self.accum:
            raise ValueError("train.batch_size must be divisible by train.grad_accum")

    def _evaluate(self, step: int) -> float:
        d, t = self.cfg["data"], self.cfg["train"]
        res = evaluate_bpc(self.model, self.valid, d["seq_len"], d.get("eval_stride", d["seq_len"]), self.device,
                           batch_size=t.get("eval_batch_size", 64), autocast_dtype=self.autocast,
                           max_chars=d.get("valid_chars"))
        self.jl.log({"event": "valid", "step": step, **res})
        self.log.info("valid step %d bpc %.4f (%d chars, stride %d)", step, res["bpc"], res["n_chars"], res["stride"])
        return res["bpc"]

    def train(self) -> dict:
        t, m = self.cfg["train"], self.model
        m.train()
        tracker = MemoryTracker(self.device)
        step, t_start, step_times = self.start_step, time.perf_counter(), []
        chars_per_step = t["batch_size"] * self.cfg["data"]["seq_len"]
        loss = torch.tensor(float("nan"))
        while step < t["max_steps"]:
            lr = lr_at(step, t["lr"], t["warmup_steps"], t["max_steps"], t.get("min_lr_ratio", 0.1))
            for g in self.opt.param_groups:
                g["lr"] = lr
            x, y = self.sampler.next()
            # Sync only on logging steps (each sync is a host round trip under WSL); see trainer.py.
            timed = (step + 1) % t["log_every"] == 0 or step == self.start_step
            if timed:
                synchronize(self.device); t0 = time.perf_counter()
            self.opt.zero_grad(set_to_none=True)
            loss = 0.0
            for xb, yb in zip(x.chunk(self.accum), y.chunk(self.accum)):
                with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.autocast is not None):
                    logits = m(xb).logits
                part = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), yb.reshape(-1)) / self.accum
                part.backward()
                loss = loss + part.detach()
            # foreach=False: the batched (foreach) norm intermittently takes ~0.6 s per call on this machine
            # (WSL, torch 2.15), five times the rest of the step; the per-tensor path is steady at ~5 ms.
            gnorm = torch.nn.utils.clip_grad_norm_(m.parameters(), t["grad_clip"], foreach=False)
            self.opt.step()
            step += 1
            if timed:
                tracker.sample(); dt = time.perf_counter() - t0; step_times.append(dt)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at step {step}")
                rec = {"event": "train", "step": step, "loss": loss.item(), "bpc": loss.item() / math.log(2), "lr": lr,
                       "grad_norm": float(gnorm), "chars_seen": step * chars_per_step, "step_time_s": dt,
                       "chars_per_s": chars_per_step / dt, "peak_mem_gib": tracker.peak_gib}
                self.jl.log(rec)
                self.log.info("step %d train bpc %.4f lr %.2e gnorm %.2f %.0f char/s mem %.2fGiB", step, rec["bpc"], lr,
                              rec["grad_norm"], rec["chars_per_s"], rec["peak_mem_gib"])
            if step % t["eval_every"] == 0 or step == t["max_steps"]:
                bpc = self._evaluate(step)
                if bpc < self.best_bpc:
                    self.best_bpc = bpc
                    save_checkpoint(self.run_dir / "best.pt", m, None, step, self.cfg, {"valid_bpc": bpc})
            if step % t["ckpt_every"] == 0 or step == t["max_steps"]:
                save_checkpoint(self.run_dir / "last.pt", m, self.opt, step, self.cfg, {"best_valid_bpc": self.best_bpc})
        warm = step_times[len(step_times) // 4:] or [float("nan")]
        summary = {"event": "train_end", "steps": step, "training_chars": (step - self.start_step) * chars_per_step,
                   "wall_clock_s": time.perf_counter() - t_start, "mean_step_s": sum(warm) / len(warm),
                   "peak_mem_gib": tracker.peak_gib, "final_train_bpc": loss.item() / math.log(2),
                   "best_valid_bpc": self.best_bpc}
        self.jl.log(summary); self.log.info("%s", summary)
        return summary
