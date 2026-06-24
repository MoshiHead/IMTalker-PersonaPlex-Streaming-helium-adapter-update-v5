"""Checkpoint schema shared by training, evaluation, and the live streaming loader.

Schema (a plain ``dict``, ``torch.save``'d):
    adapter:        HeliumToWav2VecFrontendAdapter.state_dict()
    model_config:    HeliumToWav2VecFrontendAdapter.config_dict() -- makes the
                     checkpoint self-describing so it survives future
                     architecture changes without callers hardcoding
                     constructor kwargs (see the num_layers -> num_blocks
                     breakage this replaces).
    phase:           "phase1" | "phase2"
    epoch:           int
    global_step:     int
    best_val_loss:   float
    val_metric_name: str, e.g. "frontend_loss" or "wav2vec_final_loss"
    optimizer:       optimizer.state_dict(), present only in "*_last.pt" resume points
    scaler:          GradScaler.state_dict() (fp16 AMP), optional
    train_args:      vars(argparse.Namespace) used to launch this run, for provenance
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from generator.helium_w2v_frontend_adapter import HeliumToWav2VecFrontendAdapter


def save_checkpoint(
    path: str | Path,
    *,
    model: HeliumToWav2VecFrontendAdapter,
    phase: str,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    val_metric_name: str,
    optimizer=None,
    scaler=None,
    train_args: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model  # unwrap DDP
    payload: dict[str, Any] = {
        "adapter": raw_model.state_dict(),
        "model_config": raw_model.config_dict(),
        "phase": phase,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_loss": float(best_val_loss),
        "val_metric_name": val_metric_name,
        "train_args": train_args or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scaler is not None and scaler.is_enabled():
        payload["scaler"] = scaler.state_dict()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location)
    if not isinstance(payload, dict) or "adapter" not in payload:
        # Tolerate a bare state_dict (e.g. hand-exported weights) by wrapping it.
        payload = {"adapter": payload, "model_config": None}
    return payload


def build_adapter_from_payload(
    payload: dict[str, Any],
    *,
    fallback_kwargs: dict[str, Any] | None = None,
    strict: bool = True,
) -> HeliumToWav2VecFrontendAdapter:
    """Reconstruct + load weights for a HeliumToWav2VecFrontendAdapter from a checkpoint payload.

    Prefers the checkpoint's own ``model_config`` (self-describing); falls back
    to ``fallback_kwargs`` (e.g. CLI-provided ``num_blocks``/``dropout``) only
    if the checkpoint predates ``model_config``.
    """
    model_config = payload.get("model_config")
    if model_config:
        model = HeliumToWav2VecFrontendAdapter.from_config(model_config)
    else:
        model = HeliumToWav2VecFrontendAdapter(**(fallback_kwargs or {}))
    model.load_state_dict(payload["adapter"], strict=strict)
    return model
