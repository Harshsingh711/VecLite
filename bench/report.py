"""Results JSON -> charts (PNG + SVG) and docs/benchmarks/RESULTS.md.

  python bench/report.py                                  # every bench/results/*.json
  python bench/report.py --only sift-n1000000,glove-n1183514

Chart: recall@10 (x, 0.80-1.00) vs single-threaded QPS (y, log), one line per
engine/config, Pareto frontier of the sweep. Tables: best QPS among points reaching
recall >= 0.90 / 0.95 / 0.99 (ann-benchmarks convention), build time, memory, size.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

BENCH = Path(__file__).resolve().parent
RESULTS = BENCH / "results"
DOCS = BENCH.parent / "docs" / "benchmarks"
TARGETS = (0.90, 0.95, 0.99)

# Colour follows the entity (fixed slot per engine), plus a distinct marker/dash so
# identity never depends on colour alone. Palette: validated categorical slots.
STYLE = {
    "veclite-none": ("#2a78d6", "o", "-", "VecLite HNSW (float32)"),
    "veclite-none-autocommit": ("#2a78d6", "o", "--", "VecLite HNSW, autocommit per query"),
    "veclite-sq8": ("#1baf7a", "s", "-", "VecLite HNSW + SQ8 (rerank 4)"),
    "veclite-pq": ("#6250d6", "D", "-", "VecLite HNSW + PQ (rerank 16)"),
    "sqlite-vec": ("#e34948", "*", "", "sqlite-vec vec0 (exact)"),
    "sqlite-vec-autocommit": ("#e34948", "X", "", "sqlite-vec, autocommit per query"),
    "hnswlib": ("#eb6834", "^", "-", "hnswlib (in-memory)"),
    "faiss-hnsw": ("#eda100", "v", "-", "faiss HNSWFlat (in-memory)"),
    "faiss-ivfpq": ("#008300", "P", "-", "faiss IVF-PQ + refine (in-memory)"),
}
INK, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def pareto(points):
    """Points not dominated in (recall up, qps up), sorted by recall."""
    pts = sorted(points, key=lambda p: (-p["qps"], -p["recall"]))
    out, best = [], -1.0
    for p in pts:
        if p["recall"] > best:
            out.append(p)
            best = p["recall"]
    return sorted(out, key=lambda p: p["recall"])


def qps_at(points, target):
    ok = [p for p in points if p["recall"] >= target]
    return max(ok, key=lambda p: p["qps"]) if ok else None


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", axis="y", color=GRID, linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def plot_series(ax, cfg, points, xmin):
    color, marker, ls, label = STYLE.get(cfg, ("#52514e", "o", "-", cfg))
    fr = [p for p in pareto(points) if p["recall"] >= xmin - 0.02]
    if not fr:
        return False
    xs, ys = [min(p["recall"], 1.0) for p in fr], [p["qps"] for p in fr]
    ax.plot(xs, ys, linestyle=ls or "none", marker=marker, color=color, linewidth=2,
            markersize=11 if marker == "*" else 6, markeredgecolor=SURFACE, markeredgewidth=0.8, label=label,
            clip_on=True, zorder=3)
    return True


def fig_save(fig, stem):
    DOCS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(DOCS / f"{stem}.{ext}", dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return [f"{stem}.png", f"{stem}.svg"]


def chart(res, stem):
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    fig.patch.set_facecolor("white")
    style_axes(ax)
    for cfg, e in res["engines"].items():
        if "points" in e:
            plot_series(ax, cfg, e["points"], 0.8)
    ax.set_xlim(0.8, 1.003)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Recall@10", color=INK, fontsize=10)
    ax.set_ylabel("Queries per second, 1 thread (log scale)", color=INK, fontsize=10)
    ax.set_title(f"{res['dataset'].upper()}  n={res['n']:,}  ({res['metric']}, {res['nq']} queries, k={res['k']})",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower left")
    return fig_save(fig, stem)


def chart_filtered(res, stem):
    thrs = [str(t) for t in res["thresholds"]]
    fig, axes = plt.subplots(1, len(thrs), figsize=(4.2 * len(thrs), 4.4), sharey=True)
    fig.patch.set_facecolor("white")
    for ax, t in zip(axes, thrs):
        style_axes(ax)
        for cfg, e in res["engines"].items():
            if "by_threshold" in e and t in e["by_threshold"]:
                plot_series(ax, cfg, e["by_threshold"][t], 0.5)
        ax.set_xlim(0.5, 1.005)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        sel = res["selectivity"][t] if t in res["selectivity"] else res["selectivity"][int(t)]
        ax.set_title(f"tag < {t}  ({sel:.0%} of rows pass)", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Recall@10", color=INK, fontsize=9)
    axes[0].set_ylabel("Queries per second, 1 thread (log)", color=INK, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, labelcolor=INK, loc="lower center", ncol=len(l),
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Filtered k-NN: {res['dataset'].upper()}  n={res['n']:,}  ({res['nq']} queries)", color=INK,
                 fontsize=11, x=0.01, ha="left")
    return fig_save(fig, stem)


def mb(b):
    return f"{b / 1e6:,.0f}" if b is not None else "n/a"


def fmt_q(p):
    return f"{p['qps']:,.0f} ({p['param'] if p['param'] is not None else 'exact'})" if p else "–"


def table(res):
    rows = ["| Engine / config | QPS @ R≥0.90 | QPS @ R≥0.95 | QPS @ R≥0.99 | CPU-time QPS @ R≥0.95 | Max recall | Build (s) | "
            "On-disk (MB) | Query RSS (MB) | Peak build RSS (MB) | Open + 1st query (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cfg, e in res["engines"].items():
        label = STYLE.get(cfg, (0, 0, 0, cfg))[3]
        if "error" in e:
            rows.append(f"| {label} | failed: {e['error'][:60]} ||||||||||")
            continue
        pts, b, q = e["points"], e["build"], e["query"]
        shared = "shared_with" in b
        build = "(same index)" if shared else f"{b['build_s']:.1f}"
        rss = q["rss_after"] - q["rss_before_open"]
        p95 = qps_at(pts, .95)
        cpu95 = f"{p95['cpu_qps']:,.0f}" if p95 and p95.get("cpu_qps") else "–"
        rows.append(
            f"| {label} | {fmt_q(qps_at(pts, .90))} | {fmt_q(p95)} | {fmt_q(qps_at(pts, .99))} | {cpu95} | "
            f"{max(p['recall'] for p in pts):.4f} | {build} | {mb(b['size_bytes'])} | {mb(rss)} | "
            f"{'–' if shared else mb(b['peak_rss_build'] - b['rss_before'])} | "
            f"{(q['open_s'] + q['first_query_s']) * 1e3:,.0f} |")
    return "\n".join(rows)


def latency_table(res):
    rows = ["| Engine / config | param at R≥0.95 | recall | mean (ms) | p50 (ms) | p99 (ms) |",
            "|---|---:|---:|---:|---:|---:|"]
    for cfg, e in res["engines"].items():
        if "points" not in e:
            continue
        p = qps_at(e["points"], 0.95)
        if p:
            rows.append(f"| {STYLE.get(cfg, (0, 0, 0, cfg))[3]} | {(e['param_name'] + '=' + str(p['param'])) if p['param'] is not None else 'exact'} | "
                        f"{p['recall']:.4f} | {p['lat_mean_ms']:.3f} | {p['lat_p50_ms']:.3f} | {p['lat_p99_ms']:.3f} |")
    return "\n".join(rows)


def filtered_table(res):
    thrs = [str(t) for t in res["thresholds"]]
    head = "| Engine | " + " | ".join(f"tag<{t}: QPS @ R≥0.95 | tag<{t}: max recall" for t in thrs) + " |"
    rows = [head, "|---|" + "---:|---:|" * len(thrs)]
    for cfg, e in res["engines"].items():
        if "by_threshold" not in e:
            rows.append(f"| {cfg} | failed: {e.get('error', '')[:60]} |")
            continue
        cells = []
        for t in thrs:
            pts = e["by_threshold"][t]
            p = qps_at(pts, 0.95)
            cell = fmt_q(p)
            if p and p.get("plan"):
                cell += f" [{p['plan']}]"
            viol = sum(x["filter_violations"] for x in pts)
            cells += [cell, f"{max(x['recall'] for x in pts):.3f}" + (f" ⚠ {viol} violations" if viol else "")]
        rows.append(f"| {STYLE.get(cfg, (0, 0, 0, cfg))[3]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def versions(res):
    out = {}
    for cfg, e in res["engines"].items():
        if "build" in e:
            d = e["build"].get("describe", {})
            v = e["build"].get("version") or d.get("version")
            out[cfg] = f"{v} (Python {e['build'].get('python')})"
    return out


METHODOLOGY = """\
## Methodology

* **Data.** ann-benchmarks HDF5 files (`sift-128-euclidean`, `glove-100-angular`), sha256 recorded in
  `data/checksums.json` by `bench/datasets.py verify`. `--limit N` uses the first N train vectors; ground truth
  for a subset is recomputed by exact numpy brute force (never taken from the full-dataset file).
  The first `--nq` test vectors (default 1,000) are the queries for every engine.
* **Recall@10** follows ann-benchmarks: a returned id counts if its true distance is within 1e-3 of the 10th
  true neighbour's distance (tie-robust). True distances are recomputed from the raw vectors, so engine-reported
  distances are never trusted. The JSON also stores strict id-overlap recall (`recall_ids`), duplicates,
  and missing results.
* **QPS / latency.** One process per engine, one connection/index, queries issued sequentially from Python, one
  vector per call, single thread (hnswlib `set_num_threads(1)`, faiss `omp_set_num_threads(1)`). Each operating
  point gets an untimed warm-up pass (100 queries), then `--runs` timed passes; the fastest pass is kept
  (ann-benchmarks convention). Per-query latency is wall time around the call including fetching rows.
  Python call overhead (~2 µs for a trivial SQLite statement here) is included for every engine.
* **Build.** Identical HNSW parameters where they exist: M=16, ef_construction=200. Vectors are streamed from
  HDF5 in 20k-row chunks for every engine (no engine gets the whole matrix at once). SQLite engines:
  `executemany` inside one explicit transaction; build time = inserts + `COMMIT` (VecLite builds its graph at
  commit). Build threads = all logical cores for VecLite, hnswlib and faiss; sqlite-vec has no index to build.
* **Memory.** *Query RSS* = process RSS after the sweep minus RSS before opening the index (fresh process that
  only opened/loaded the persisted index). *Peak build RSS* = peak working set during build minus RSS before.
  SQLite engines use `PRAGMA cache_size` = 1 GiB (configurable) and the page cache counts toward their RSS.
* **On-disk size.** SQLite database file(s); for hnswlib/faiss, the serialized index file.
* **Open + 1st query.** Fresh process: open connection / load index file, then one query. VecLite loads its graph
  from the shadow tables lazily on the first query, so this is its cold-start cost.
"""

FINDINGS = """## VecLite observations (1M runs, 2026-11-26)

1. **Unfiltered speed matches or beats the in-memory libraries.** SIFT-1M, single thread, through SQL:
   8,096 / 6,600 / 2,731 QPS at recall 0.90 / 0.95 / 0.99, vs hnswlib 6,354 / 5,136 / 2,113 and faiss
   HNSWFlat 6,238 / 5,327 / 1,935 (about 1.25x hnswlib). p50 latency at recall 0.96 is 0.15 ms.
2. **GloVe is hard for every HNSW engine at M=16.** All three top out near recall 0.94 at ef=512
   (VecLite 0.9428, hnswlib 0.9429, faiss 0.9380), so no engine reaches the 0.95 column. At recall 0.90
   VecLite gives 1,729 QPS (SQ8: 2,041), hnswlib 1,708, faiss 873.
3. **SQ8 builds 2.7x faster** (SIFT-1M: 45.9 s vs 122.3 s) and uses 15% less query memory, at the same
   recall and about 10% lower QPS. It is larger on disk because the float32 vectors stay in the data table
   (the source of truth) and the 1-byte codes are stored with the graph.
4. **PQ (rerank 16)** reaches recall 0.9988 on SIFT-1M and 0.9065 on GloVe. It re-scores 160 candidates
   with float32 vectors read from SQLite, so it is slower per query; use it when memory matters more.
5. **Filtered search.** With `tag < T` filters, VecLite beats hnswlib and faiss at every selectivity on
   SIFT-1M (50%: 5,186 vs 4,036 / 3,537 QPS; 10%: 3,016 vs 2,025 / 1,875; 1%: 463 via brute force vs 426,
   faiss below 0.95). The planner switches to brute force over the allowed rows at 1%.
6. **vs sqlite-vec.** sqlite-vec is exact and takes about 480 ms per query at 1M; VecLite at recall 0.96 is
   about 3,200x faster (0.15 ms).
7. **Cold start.** Opening the database and running the first query takes about 1.8 s at 1M (graph load from
   the shadow tables), vs 2.4 s for hnswlib `load_index` and 0.26 s for faiss.
8. **Memory.** Query RSS is higher than hnswlib (1.56 GB vs 0.84 GB on SIFT-1M): it includes the SQLite page
   cache (set to 1 GiB here) on top of the in-memory graph and vectors.
9. **SQL layer overhead is negligible** (100k check): `bench_core.exe` (C++ core) gave 27.7k / 15.8k / 5.4k
   QPS at ef=10/32/128, VecLite through Python `sqlite3` gave 30.6k / 16.3k / 5.8k.
10. **Not VecLite:** autocommit SELECTs cost about 90 us each on this Windows machine (see above).
"""

FAIRNESS = """\
## What is not apples-to-apples

* **SQL vs in-process library.** VecLite and sqlite-vec are queried through SQLite (statement step, row
  materialisation, Python `sqlite3` bindings); hnswlib and faiss are called directly with a NumPy array. Both
  paths pay Python overhead, but the SQL path does more per query. hnswlib/faiss are reference points, not
  drop-in alternatives (no persistence, transactions or SQL filtering).
* **SQLite transaction mode.** Main SQLite lines run all queries inside one read transaction (`BEGIN` once).
  On this Windows machine an *autocommit* SELECT costs ~90 µs extra (file lock/unlock + change-counter check;
  measured on a plain table with no extension loaded: 96 µs autocommit vs 2 µs in a read transaction). The
  `autocommit per query` line shows VecLite as a naive application would see it.
* **sqlite-vec is exact brute force** (one operating point, recall 1.0). It is the natural "SQLite without an
  ANN index" baseline, not a competing ANN index. The PyPI wheel is used as shipped.
* **Quantized VecLite** re-scores `k * rerank` candidates (SQ8: 40, PQ: 160) with exact float32 vectors read
  from the data table, so its effective ef is `max(ef, k * rerank)`; lower sweep points collapse onto it.
  faiss IVF-PQ is wrapped in `IndexRefineFlat(k_factor=4)` to be comparable; its sweep knob is nprobe, not ef.
* **faiss HNSW / IVF on angular data** use inner product on L2-normalised vectors (equivalent ranking to cosine).
* **hnswlib runs under a different interpreter** (conda-forge CPython 3.12; no hnswlib wheel for CPython 3.14).
  NumPy/h5py versions match; per-call overhead may differ slightly between interpreter versions.
* **Filtered search.** hnswlib's filter is a Python callable invoked per visited candidate (interpreter
  overhead); faiss uses a C++ `IDSelectorBitmap`; VecLite builds an allow-list from an indexed metadata column
  and chooses between filtered graph search and brute force over the allowed rows (`[plan]` in the filtered
  table, mirrored from the planner in `src/sqlite/vtab.cpp`); sqlite-vec filters inside its exact scan.
* **Shared machine.** Other workloads may have been running; build times (multi-threaded) are the most sensitive.
* **pgvector** is not available locally; it is future work.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma list of result tags (file stems) to include")
    ap.add_argument("--out", default=str(DOCS / "RESULTS.md"))
    a = ap.parse_args()
    files = sorted(RESULTS.glob("*.json"))
    if a.only:
        keep = set(a.only.split(","))
        files = [f for f in files if f.stem.removesuffix("-filtered") in keep]
    if not files:
        sys.exit("no results in bench/results/")
    main_res = [json.loads(f.read_text()) for f in files if not f.stem.endswith("-filtered")]
    filt_res = [json.loads(f.read_text()) for f in files if f.stem.endswith("-filtered")]
    machine = (main_res or filt_res)[0]["machine"]
    subset = any(r["n"] < {"sift": 1_000_000, "glove": 1_183_514}.get(r["dataset"], 0) for r in main_res + filt_res)

    md = ["# VecLite benchmark results", ""]
    if subset:
        md += ["> **Subset validation run.** At least one dataset below uses `--limit` (first N train vectors, "
               "brute-force ground truth). These numbers validate the harness; full-size results come from the "
               "commands in `bench/README.md`.", ""]
    md += ["## Machine", "",
           f"* CPU: {machine['cpu']} ({machine['physical_cores']} cores / {machine['logical_cores']} threads)",
           f"* RAM: {machine['ram_gb']} GiB", f"* OS: {machine['os']}",
           f"* Python {machine['python']}, SQLite {machine['sqlite']}, NumPy {machine['numpy']}",
           "* Note: the machine was shared with other workloads during measurement.", ""]
    md += ["## Commands", "", "```"]
    cmds = []
    for r in main_res + filt_res:
        for e in r["engines"].values():
            c = e.get("command")
            if c and c not in cmds:
                cmds.append(c)
    md += ["python bench/datasets.py download sift glove", "python bench/datasets.py verify sift glove", *cmds,
           "python bench/report.py" + (f" --only {a.only}" if a.only else ""), "```", ""]

    for r in main_res:
        stem = f"{r['dataset']}-n{r['n']}"
        imgs = chart(r, stem)
        md += [f"## {r['dataset'].upper()} (n = {r['n']:,}, {r['metric']}, {r['nq']} queries, k = {r['k']})", "",
               f"Ground truth: {r['ground_truth']}.", "", f"![{stem}]({imgs[0]})", "",
               f"Vector chart: [{imgs[1]}]({imgs[1]})", "",
               "QPS = best single-thread QPS among sweep points reaching the recall target (sweep value in "
               "parentheses: ef, or nprobe for IVF-PQ).", "", table(r), "",
               "Latency at the cheapest point reaching recall ≥ 0.95:", "", latency_table(r), "",
               "Library versions: " + "; ".join(f"`{k}` {v}" for k, v in versions(r).items()), ""]
    for r in filt_res:
        stem = f"{r['dataset']}-n{r['n']}-filtered"
        imgs = chart_filtered(r, stem)
        md += [f"## Filtered: {r['dataset'].upper()} (n = {r['n']:,}, {r['nq']} queries, predicate `{r['predicate']}`)",
               "", f"![{stem}]({imgs[0]})", "",
               "Chart x-axis starts at 0.5 here because filtered graph search can lose recall at low selectivity. "
               "`[brute]`/`[graph]` = VecLite planner choice at that point.", "", filtered_table(r), ""]
    md += [METHODOLOGY, FAIRNESS, FINDINGS]
    Path(a.out).write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
