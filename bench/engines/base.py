from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Shared build parameters (identical wherever the engine has the knob).
M = 16
EF_CONSTRUCTION = 200
EF_SWEEP = [10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
NPROBE_SWEEP = [1, 2, 4, 8, 16, 32, 64, 128, 256]
TAG_MOD = 100  # filtered benchmark: tag = id % 100


class Engine:
    name = "base"
    param_name = "ef"
    exact = False  # True -> single operating point, no sweep

    def __init__(self, workdir: str, dim: int, metric: str, build_threads: int = 0, tags: bool = False,
                 sqlite_cache_mb: int = 1024, **kw):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.metric = metric  # "l2" | "cosine"
        self.build_threads = build_threads or os.cpu_count()
        self.tags = tags
        self.sqlite_cache_mb = sqlite_cache_mb
        self.extra = kw

    # Description of everything that affects results, stored in the JSON.
    def describe(self) -> dict:
        return {"engine": self.name, "metric": self.metric, "M": M, "ef_construction": EF_CONSTRUCTION,
                "build_threads": self.build_threads}

    def sweep(self) -> list:
        return [None] if self.exact else list(EF_SWEEP)

    def build(self, chunks, n: int) -> dict:
        raise NotImplementedError

    def open(self) -> None:
        raise NotImplementedError

    def set_param(self, p) -> None:
        self.param = p

    def query(self, q: np.ndarray, k: int) -> np.ndarray:
        raise NotImplementedError

    def query_filtered(self, q: np.ndarray, k: int, threshold: int) -> np.ndarray:
        raise NotImplementedError(f"{self.name} has no filtered search")

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.workdir.iterdir() if p.is_file())

    def close(self) -> None:
        pass


def pad(ids, k: int) -> np.ndarray:
    out = np.full(k, -1, dtype=np.int64)
    ids = np.asarray(ids, dtype=np.int64)[:k]
    out[: len(ids)] = ids
    return out


def normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return np.ascontiguousarray(x / n, dtype=np.float32)
