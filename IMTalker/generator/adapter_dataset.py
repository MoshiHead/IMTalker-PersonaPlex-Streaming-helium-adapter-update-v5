"""Dataset for cached (Helium, Wav2Vec2-teacher) fixed-length window pairs.

Each window is produced once by ``prepare_helium_w2v_dataset.py`` and cached as
a single ``.pt`` shard:
    {
      "helium":   float16 [T_h, 4096]   raw Moshi/Helium hidden states @ 12.5Hz
      "frontend": float16 [T_w, 768]    Wav2Vec2 feature_projection output (teacher)
      "final":    float16 [T_w, 768]    Wav2Vec2 frozen encoder last_hidden_state (teacher)
      "utt_id": str, "window_idx": int, "split": str,
    }

Because the cache is built from fixed-duration, zero-padded-at-the-tail audio
windows, every shard in a manifest has identical T_h and T_w -- batching is
therefore a plain ``torch.stack``, no padding/masking needed at train time.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

MANIFEST_TRAIN = "train_manifest.txt"
MANIFEST_VAL = "val_manifest.txt"


def write_manifest(path: str | Path, shard_paths: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in shard_paths:
            f.write(str(p) + "\n")


def read_manifest(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


class HeliumWav2VecWindowDataset(Dataset):
    """One example == one cached fixed-length (helium, frontend, final) shard."""

    def __init__(self, manifest_path: str | Path, cache_dir: str | Path | None = None):
        self.shard_paths = read_manifest(manifest_path)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if not self.shard_paths:
            raise ValueError(f"Manifest {manifest_path} is empty")

    def __len__(self) -> int:
        return len(self.shard_paths)

    def _resolve(self, p: str) -> Path:
        path = Path(p)
        if path.is_absolute() or self.cache_dir is None:
            return path
        return self.cache_dir / path

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        shard = torch.load(self._resolve(self.shard_paths[idx]), map_location="cpu")
        return {
            "helium": shard["helium"].float(),
            "frontend": shard["frontend"].float(),
            "final": shard["final"].float(),
        }


def collate_windows(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {
        "helium": torch.stack([b["helium"] for b in batch], dim=0),
        "frontend": torch.stack([b["frontend"] for b in batch], dim=0),
        "final": torch.stack([b["final"] for b in batch], dim=0),
    }
