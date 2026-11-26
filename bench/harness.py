"""Shared orchestration for run.py and filtered.py: spawning workers, recall/latency
metrics, machine description."""
from __future__ import annotations

import json
import os
import platform
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import datasets
import engines

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
WORK = datasets.DATA / "work"
RESULTS = BENCH / "results"
EPS = 1e-3  # ann-benchmarks' tie tolerance for knn recall


def default_alt_python() -> str:
    for p in (ROOT / ".venv-bench-conda" / "python.exe", ROOT / ".venv-bench-conda" / "bin" / "python"):
        if p.exists():
            return str(p)
    return sys.executable


def python_for(config: str, alt_python: str) -> str:
    return alt_python if config in engines.NEEDS_ALT_PYTHON else sys.executable


def tag(dataset: str, limit: int | None) -> str:
    return f"{dataset}-n{datasets.n_base(dataset, limit)}"


def base_config(config: str) -> str:
    """'-autocommit' variants query the same on-disk index as their base config."""
    return config.removesuffix("-autocommit")


def workdir(dataset: str, limit: int | None, config: str, tags: bool) -> Path:
    # hnswlib/faiss filter by id, so they never need a tag column -> share the build.
    config = base_config(config)
    sqlite_engine = config.startswith("veclite") or config == "sqlite-vec"
    return WORK / tag(dataset, limit) / (config + ("-tags" if tags and sqlite_engine else ""))


def run_worker(py: str, args: list[str], log) -> None:
    cmd = [py, str(BENCH / "worker.py"), *args]
    log(f"$ {' '.join(cmd)}")
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    sys.stdout.flush()
    p = subprocess.run(cmd, env=env, cwd=str(ROOT))
    if p.returncode:
        raise RuntimeError(f"worker failed ({p.returncode}): {' '.join(cmd)}")


def build(config, dataset, limit, a, tags=False, log=print) -> dict:
    wd = workdir(dataset, limit, config, tags)
    out = wd / "build.json"
    shared = config != base_config(config)
    if shared and out.exists():
        log(f"[{config}] shares the {base_config(config)} build in {wd}")
        return json.loads(out.read_text()) | {"shared_with": base_config(config)}
    config = base_config(config)
    if a.reuse and out.exists():
        log(f"[{config}] reusing build in {wd}")
        return json.loads(out.read_text())
    wd.mkdir(parents=True, exist_ok=True)
    args = ["build", "--config", config, "--dataset", dataset, "--workdir", str(wd), "--out", str(out),
            "--build-threads", str(a.build_threads), "--sqlite-cache-mb", str(a.sqlite_cache_mb)]
    if limit:
        args += ["--limit", str(limit)]
    if tags:
        args.append("--tags")
    t = time.perf_counter()
    run_worker(python_for(config, a.alt_python), args, log)
    r = json.loads(out.read_text())
    log(f"[{config}] build {r['build_s']:.1f}s (process {time.perf_counter() - t:.1f}s), "
        f"size {r['size_bytes'] / 1e6:.0f} MB")
    return r


def runs_args(config, a) -> list[str]:
    # Exact brute force (sqlite-vec) has a single operating point whose QPS is very stable
    # and very slow at 1M; fewer timed passes keep a full run tractable.
    if config.startswith("sqlite-vec"):
        return ["--runs", str(a.exact_runs), "--warmup", str(min(a.warmup, 20))]
    return ["--runs", str(a.runs), "--warmup", str(a.warmup)]


def query(config, dataset, limit, a, nq, tags=False, filt="", params="", log=print):
    wd = workdir(dataset, limit, config, tags)
    stem = "query" + ("-autocommit" if config.endswith("-autocommit") else "")
    out = wd / (f"{stem}-f{filt.replace(',', '_')}.npz" if filt else f"{stem}.npz")
    args = ["query", "--config", config, "--dataset", dataset, "--workdir", str(wd), "--out", str(out),
            "--nq", str(nq), "--k", str(a.k), *runs_args(config, a),
            "--sqlite-cache-mb", str(a.sqlite_cache_mb)]
    if limit:
        args += ["--limit", str(limit)]
    if tags:
        args.append("--tags")
    if filt:
        args += ["--filter", filt]
    if params:
        args += ["--params", params]
    run_worker(python_for(config, a.alt_python), args, log)
    z = np.load(out)
    return {k: z[k] for k in z.files if k != "meta"} | {"meta": json.loads(str(z["meta"]))}


def recall(dataset: str, q: np.ndarray, ids: np.ndarray, gt_dist: np.ndarray, k: int, allowed=None) -> dict:
    """ann-benchmarks knn recall: a returned id counts if its TRUE distance is within
    EPS of the k-th true neighbour's distance (robust to exact ties / duplicates).
    Duplicated ids count once; -1 (missing) and ids violating `allowed` count as misses.
    Strict id-set overlap with the ground-truth ids is computed by recall_ids()."""
    metric = datasets.DATASETS[dataset]["metric"]
    nq = len(ids)
    ids = ids[:, :k]
    valid = ids >= 0
    # de-duplicate within a row
    srt = np.sort(np.where(valid, ids, -1), axis=1)
    dup = np.zeros_like(valid)
    dup[:, 1:] = (srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)
    ndup = int(dup.sum())
    violations = 0
    if allowed is not None:
        bad = valid & ~allowed(np.where(valid, ids, 0))
        violations = int(bad.sum())
        valid &= ~bad
    x = datasets.train_rows(dataset, np.where(valid, ids, 0).ravel()).reshape(nq, k, -1).astype(np.float64)
    qq = q[:nq, None, :].astype(np.float64)
    if metric == "l2":
        d = np.sqrt(((x - qq) ** 2).sum(-1))
    else:
        xn = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-300)
        qn = qq / np.maximum(np.linalg.norm(qq, axis=-1, keepdims=True), 1e-300)
        d = 1.0 - (xn * qn).sum(-1)
    thr = gt_dist[:nq, k - 1][:, None] + EPS
    # count each distinct id once
    hit = valid & (d <= thr)
    uniq_hits = []
    for i in range(nq):
        uniq_hits.append(len(set(ids[i][hit[i]].tolist())))
    return {"recall": float(np.mean(uniq_hits) / k), "duplicates": ndup, "filter_violations": violations,
            "missing": int((ids < 0).sum())}


def recall_ids(ids: np.ndarray, gt_ids: np.ndarray, k: int) -> float:
    return float(np.mean([len(set(a[:k].tolist()) & set(b[:k].tolist())) / k for a, b in zip(ids, gt_ids)]))


def latency_stats(lat_ms: np.ndarray, wall_s: float, cpu_s: float | None = None) -> dict:
    return {"qps": len(lat_ms) / wall_s, "cpu_qps": (len(lat_ms) / cpu_s) if cpu_s else None, "lat_mean_ms": float(lat_ms.mean()),
            "lat_p50_ms": float(np.percentile(lat_ms, 50)), "lat_p99_ms": float(np.percentile(lat_ms, 99))}


def machine() -> dict:
    import psutil

    cpu = platform.processor()
    if sys.platform == "win32":
        try:
            import winreg

            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return {"cpu": cpu, "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "os": platform.platform(),
            "python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version, "numpy": np.__version__,
            "load_avg_note": "other processes may have been using the CPU during this run"}


def add_common_args(ap) -> None:
    ap.add_argument("--datasets", default="sift,glove")
    ap.add_argument("--limit", type=int, default=None, help="first N train vectors (GT recomputed by brute force)")
    ap.add_argument("--runs", type=int, default=2, help="timed passes per point; fastest is kept")
    ap.add_argument("--exact-runs", type=int, default=1, help="timed passes for exact engines (sqlite-vec)")
    ap.add_argument("--warmup", type=int, default=100, help="untimed warm-up queries per point")
    ap.add_argument("--build-threads", type=int, default=0, help="0 = all logical cores (same for every engine)")
    ap.add_argument("--sqlite-cache-mb", type=int, default=1024, help="PRAGMA cache_size for both SQLite engines")
    ap.add_argument("--alt-python", default=default_alt_python(), help="interpreter for hnswlib (conda env)")
    ap.add_argument("--reuse", action="store_true", help="reuse existing builds in data/work")
    ap.add_argument("--k", type=int, default=10)
