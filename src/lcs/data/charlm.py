"""Character-level data for enwik8 and text8: download and split, random training crops, and evaluation windows."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

URLS = {"enwik8": "http://mattmahoney.net/dc/enwik8.zip", "text8": "http://mattmahoney.net/dc/text8.zip"}
TOTAL_BYTES = 100_000_000
SPLITS = {"train": (0, 90_000_000), "valid": (90_000_000, 95_000_000), "test": (95_000_000, 100_000_000)}
VOCAB_SIZE = 256


def prepare(name: str, out_dir: str | Path) -> Path:
    """Download `name`, check its size, and write train/valid/test as raw uint8 files. Idempotent."""
    out = Path(out_dir) / name
    if all((out / f"{s}.bin").exists() for s in SPLITS):
        return out
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URLS[name]) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = z.read(name)
    if len(raw) != TOTAL_BYTES:
        raise RuntimeError(f"{name}: expected {TOTAL_BYTES} bytes, got {len(raw)}")
    data = np.frombuffer(raw, dtype=np.uint8)
    for split, (a, b) in SPLITS.items():
        data[a:b].tofile(out / f"{split}.bin")
    return out


def load_split(data_dir: str | Path, split: str) -> torch.Tensor:
    """Returns a 1-D uint8 tensor (CPU)."""
    path = Path(data_dir) / f"{split}.bin"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_charlm.py first")
    return torch.from_numpy(np.fromfile(path, dtype=np.uint8))


class RandomCropSampler:
    """Draws [B, T+1] windows at uniformly random offsets. `data` lives on the training device, so
    a batch is one gather with no host round trip."""

    def __init__(self, data: torch.Tensor, seq_len: int, batch_size: int, seed: int):
        if len(data) < seq_len + 1:
            raise ValueError("data shorter than one window")
        self.data, self.T, self.B = data, seq_len, batch_size
        self.gen = torch.Generator(device=data.device).manual_seed(seed)
        self.offsets = torch.arange(seq_len + 1, device=data.device)

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        start = torch.randint(0, len(self.data) - self.T, (self.B,), generator=self.gen, device=self.data.device)
        w = self.data[start[:, None] + self.offsets].long()
        return w[:, :-1], w[:, 1:]


def eval_windows(n: int, seq_len: int, stride: int) -> list[tuple[int, int]]:
    """Windows that score every target 1..n-1 exactly once.

    Returns (start, n_score): the window reads data[start:start+seq_len] and scores its last
    `n_score` targets. Apart from the first window, every scored character therefore has at least
    seq_len - stride characters of context. stride == seq_len is the non-overlapping case.
    """
    if not 1 <= stride <= seq_len:
        raise ValueError("need 1 <= stride <= seq_len")
    if n < seq_len + 1:
        raise ValueError("data shorter than one window")
    wins = [(0, seq_len)]
    done = seq_len                       # targets 1..done are scored
    while done + stride <= n - 1:
        done += stride
        wins.append((done - seq_len, stride))
    if done < n - 1:
        wins.append((n - 1 - seq_len, n - 1 - done))
    return wins
