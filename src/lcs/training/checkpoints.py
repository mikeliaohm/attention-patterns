"""Checkpoint saving and loading, with tensors stored on CPU so a checkpoint loads on any device."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None,
                    step: int, config: dict, extra: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "config": config,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None,
                    device: torch.device | str = "cpu") -> dict[str, Any]:
    state = torch.load(Path(path), map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.to(device)
    if optimizer is not None and state["optimizer"] is not None:
        optimizer.load_state_dict(state["optimizer"])
    return state


def load_model(path: str | Path, model_overrides: dict | None = None) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build the model stored at `path` on CPU, for evaluation. `path` is a training checkpoint or a LoRA adapter
    written by scripts/finetune_recall.py; for an adapter the base checkpoint it names is loaded first and the
    adapter is applied on top. A fully fine-tuned model (finetuned.pt) is an ordinary checkpoint. `model_overrides`
    replaces keys of the stored model config (for example memory_grad). Returns (model, state) where
    state["config"] is the base run's config with the overrides applied."""
    from lcs.models.lora import add_lora, load_lora_state_dict
    from lcs.models.transformer import build_model
    state = torch.load(Path(path), map_location="cpu", weights_only=False)
    if "lora" not in state:
        state["config"] = {**state["config"], "model": {**state["config"]["model"], **(model_overrides or {})}}
        model = build_model(state["config"]["model"])
        model.load_state_dict(state["model"])
        return model, state
    base = torch.load(Path(state["base_checkpoint"]), map_location="cpu", weights_only=False)
    model = build_model(base["config"]["model"])
    model.load_state_dict(base["model"])
    add_lora(model, **state["lora_config"])
    load_lora_state_dict(model, state["lora"])
    return model, {**state, "config": base["config"], "finetune_config": state["config"], "base_step": base["step"]}
