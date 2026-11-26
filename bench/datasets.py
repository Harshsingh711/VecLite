"""Dataset download, verification, ground truth, and .fvecs/.ivecs export.

Datasets come from ann-benchmarks.com (HDF5 with train/test/neighbors/distances).

  python bench/datasets.py download sift glove
  python bench/datasets.py verify sift glove
  python bench/datasets.py export sift --limit 100000 --nq 1000   # .fvecs/.ivecs for bench_core.exe
  python bench/datasets.py gt sift --limit 100000 --nq 1000       # precompute/caches ground truth

Ground truth rules
  * Full dataset (no --limit): the published `neighbors`/`distances` arrays are used.
  * Subset (--limit N, first N train vectors): ground truth is recomputed by exact
    numpy brute force over those N vectors (the published file is for the full set
    and would be wrong). Cached in data/gt/.
  * Angular datasets: distance = 1 - cos(q, x). Zero vectors stay zero (distance 1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("VECLITE_BENCH_DATA", ROOT / "data"))

DATASETS = {
    "sift": {
        "file": "sift-128-euclidean.hdf5",
        "url": "http://ann-benchmarks.com/sift-128-euclidean.hdf5",
        "metric": "l2",
        "dim": 128,
        "n_train": 1_000_000,
        "n_test": 10_000,
    },
    "glove": {
        "file": "glove-100-angular.hdf5",
        "url": "http://ann-benchmarks.com/glove-100-angular.hdf5",
        "metric": "cosine",
        "dim": 100,
        "n_train": 1_183_514,
        "n_test": 10_000,
    },
}

CHUNK = 20_000  # rows per streamed chunk (~10 MB for 128-d float32)


def path(name: str) -> Path:
    return DATA / DATASETS[name]["file"]


def h5(name: str):
    import h5py

    p = path(name)
    if not p.exists():
        sys.exit(f"{p} missing; run: python bench/datasets.py download {name}")
    return h5py.File(p, "r")


def n_base(name: str, limit: int | None) -> int:
    n = DATASETS[name]["n_train"]
    return min(n, limit) if limit else n


def iter_train(name: str, limit: int | None = None, chunk: int = CHUNK):
    """Yield (start_index, float32 array) chunks of the first `limit` train vectors.

    Never materialises the whole train set, so a 1M-vector load stays at ~chunk size."""
    with h5(name) as f:
        ds = f["train"]
        n = n_base(name, limit)
        for s in range(0, n, chunk):
            yield s, np.ascontiguousarray(ds[s : min(n, s + chunk)], dtype=np.float32)


def queries(name: str, nq: int) -> np.ndarray:
    with h5(name) as f:
        return np.ascontiguousarray(f["test"][:nq], dtype=np.float32)


def train_memmap(name: str) -> np.ndarray:
    """Read-only memmap of the full train set (data/npy/<name>-train.npy, created once by
    streaming from HDF5). Used only by the evaluator to recompute true distances of
    returned ids; engines always stream from HDF5 via iter_train()."""
    p = DATA / "npy" / f"{name}-train.npy"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        spec = DATASETS[name]
        tmp = p.with_suffix(".tmp.npy")
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(spec["n_train"], spec["dim"]))
        for s, x in iter_train(name):
            mm[s : s + len(x)] = x
        mm.flush()
        del mm
        tmp.replace(p)
    return np.load(p, mmap_mode="r")


def train_rows(name: str, ids: np.ndarray) -> np.ndarray:
    """Fetch specific train rows (any order, duplicates allowed)."""
    ids = np.asarray(ids, dtype=np.int64)
    return np.asarray(train_memmap(name)[ids], dtype=np.float32)


def normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def distances(metric: str, q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Exact distances (float64) between q [d] or [nq,d] and x [n,d]."""
    q = np.atleast_2d(q).astype(np.float64)
    x = x.astype(np.float64)
    if metric == "l2":
        d2 = (q * q).sum(1)[:, None] + (x * x).sum(1)[None, :] - 2.0 * q @ x.T
        return np.sqrt(np.maximum(d2, 0.0))
    qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-300)
    xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-300)
    return 1.0 - qn @ xn.T


def brute_force_gt(name: str, q: np.ndarray, limit: int | None, k: int = 100, mask_fn=None):
    """Exact top-k (ids, distances) over the first `limit` train vectors.

    mask_fn(global_ids) -> bool array restricts the candidate set (filtered GT)."""
    metric = DATASETS[name]["metric"]
    nq = len(q)
    best_d = np.full((nq, k), np.inf)
    best_i = np.full((nq, k), -1, dtype=np.int64)
    for s, x in iter_train(name, limit):
        ids = np.arange(s, s + len(x))
        if mask_fn is not None:
            m = mask_fn(ids)
            x, ids = x[m], ids[m]
            if len(ids) == 0:
                continue
        d = distances(metric, q, x)
        cd = np.concatenate([best_d, d], axis=1)
        ci = np.concatenate([best_i, np.broadcast_to(ids, (nq, len(ids)))], axis=1)
        part = np.argpartition(cd, k - 1, axis=1)[:, :k]
        best_d = np.take_along_axis(cd, part, 1)
        best_i = np.take_along_axis(ci, part, 1)
    order = np.argsort(best_d, axis=1, kind="stable")
    return np.take_along_axis(best_i, order, 1), np.take_along_axis(best_d, order, 1)


def ground_truth(name: str, limit: int | None, nq: int, k: int = 100):
    """(ids [nq,k] int64, distances [nq,k] float64), see module docstring."""
    full = n_base(name, limit) == DATASETS[name]["n_train"]
    if full:
        with h5(name) as f:
            ids = np.asarray(f["neighbors"][:nq, :k], dtype=np.int64)
            dist = np.asarray(f["distances"][:nq, :k], dtype=np.float64)
        return ids, dist
    cache = DATA / "gt" / f"{name}-n{n_base(name, limit)}-q{nq}-k{k}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["ids"], z["dist"]
    t = time.perf_counter()
    ids, dist = brute_force_gt(name, queries(name, nq), limit, k)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, ids=ids, dist=dist)
    print(f"[gt] {name} n={n_base(name, limit)} nq={nq}: brute force {time.perf_counter() - t:.1f}s -> {cache}")
    return ids, dist


# ---------------------------------------------------------------- CLI actions
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def download(name: str) -> None:
    p = path(name)
    if p.exists():
        print(f"[download] {p.name} already present ({p.stat().st_size / 1e6:.0f} MB)")
        return
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    url = DATASETS[name]["url"]
    print(f"[download] {url} -> {p}")
    req = urllib.request.Request(url, headers={"User-Agent": "veclite-bench"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as out:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while b := r.read(1 << 22):
            out.write(b)
            done += len(b)
            if total:
                print(f"\r  {done / 1e6:7.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    tmp.replace(p)


def verify(name: str) -> bool:
    """Structural checks + a sampled ground-truth check. Records sha256 on first run
    in data/checksums.json and compares against it afterwards (ann-benchmarks does
    not publish checksums, so this detects later corruption, not a bad download)."""
    spec = DATASETS[name]
    ok = True
    with h5(name) as f:
        want = {"train": (spec["n_train"], spec["dim"]), "test": (spec["n_test"], spec["dim"]),
                "neighbors": (spec["n_test"], 100), "distances": (spec["n_test"], 100)}
        for k, shp in want.items():
            if k not in f or f[k].shape != shp:
                print(f"[verify] {name}: {k} shape {f[k].shape if k in f else None} != {shp}")
                ok = False
        metric_attr = f.attrs.get("distance")
        if (metric_attr == "euclidean") != (spec["metric"] == "l2"):
            print(f"[verify] {name}: unexpected distance attr {metric_attr}")
            ok = False
        # Recompute exact top-10 for 3 queries over the full train set; must match file.
        q = np.asarray(f["test"][:3], np.float32)
        gt = np.asarray(f["neighbors"][:3, :10])
        gtd = np.asarray(f["distances"][:3, :10], np.float64)
    ids, dist = brute_force_gt(name, q, None, 10)
    # Compare distances (ids may legitimately differ on exact ties).
    if not np.allclose(dist, gtd, rtol=1e-3, atol=1e-4):
        print(f"[verify] {name}: brute-force distances disagree with file\n{dist}\n{gtd}")
        ok = False
    overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, gt)])
    print(f"[verify] {name}: shapes ok={ok}, sampled GT id overlap={overlap:.3f}")
    sums = DATA / "checksums.json"
    known = json.loads(sums.read_text()) if sums.exists() else {}
    h = sha256(path(name))
    if spec["file"] in known and known[spec["file"]] != h:
        print(f"[verify] {name}: sha256 changed! {h} != {known[spec['file']]}")
        ok = False
    known[spec["file"]] = h
    sums.write_text(json.dumps(known, indent=2))
    print(f"[verify] {name}: sha256 {h}  {'OK' if ok else 'FAILED'}")
    return ok


def write_vecs(p: Path, chunks, dtype) -> None:
    with open(p, "wb") as out:
        for x in chunks:
            x = np.ascontiguousarray(x, dtype=dtype)
            rows = np.empty((len(x), x.shape[1] + 1), dtype=np.int32)
            rows[:, 0] = x.shape[1]
            rows[:, 1:] = x.view(np.int32)
            out.write(rows.tobytes())


def export(name: str, limit: int | None, nq: int) -> None:
    """Write <name>[-n<N>]_{base,query}.fvecs and _groundtruth.ivecs (top-100, 0-based ids)."""
    n = n_base(name, limit)
    tag = name if n == DATASETS[name]["n_train"] else f"{name}-n{n}"
    out = DATA / "vecs"
    out.mkdir(parents=True, exist_ok=True)
    spec = DATASETS[name]
    # bench_core normalises vectors itself for --metric cosine, so raw vectors are fine.
    write_vecs(out / f"{tag}_base.fvecs", (x for _, x in iter_train(name, limit)), np.float32)
    write_vecs(out / f"{tag}_query.fvecs", [queries(name, nq)], np.float32)
    ids, _ = ground_truth(name, limit, nq, 100)
    write_vecs(out / f"{tag}_groundtruth.ivecs", [ids.astype(np.int32)], np.int32)
    print(f"[export] {out / tag}_{{base,query,groundtruth}}.*vecs  (n={n}, nq={nq}, metric={spec['metric']})")
    print(f"  build\\bench_core.exe --base {out / tag}_base.fvecs --query {out / tag}_query.fvecs "
          f"--gt {out / tag}_groundtruth.ivecs --metric {spec['metric']} --M 16 --efc 200 "
          f"--ef 10,16,24,32,48,64,96,128,192,256,384,512")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["download", "verify", "export", "gt"])
    ap.add_argument("names", nargs="+", choices=list(DATASETS))
    ap.add_argument("--limit", type=int, default=None, help="use the first N train vectors")
    ap.add_argument("--nq", type=int, default=1000)
    a = ap.parse_args()
    ok = True
    for name in a.names:
        if a.action == "download":
            download(name)
        elif a.action == "verify":
            ok &= verify(name)
        elif a.action == "export":
            export(name, a.limit, a.nq)
        else:
            ground_truth(name, a.limit, a.nq)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
