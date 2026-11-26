"""Evaluate retrieval (and optionally answers) on SQuAD v1.1 dev questions.

Retrieval: each SQuAD question has exactly one gold paragraph in the corpus. We report
Recall@1/5/10 (gold paragraph in the top k) and MRR@10 for vector, BM25 and hybrid search,
plus per-query latency. A subset is also searched exactly (ef=0, brute force) to measure how
much the approximate HNSW index loses versus exact search, with an ef sweep.

Answers (only if ANTHROPIC_API_KEY is set): on a sample, retrieve hybrid top-5, ask Claude
for a short extractive answer, and score exact match / token F1 against the SQuAD gold answers.

Examples:
  python eval.py                         # all ~10.5k questions, writes RESULTS.md
  python eval.py --sample 1000 --no-write
  python eval.py --answer-sample 200 --model claude-sonnet-5-5
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import json
import os
import platform
import random
import re
import statistics
import string
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import common
from common import Embedder

HERE = Path(__file__).resolve().parent
KS = (1, 5, 10)


# --------------------------------------------------------------------- metrics
def rank_of(gold, ids):
    try:
        return ids.index(gold) + 1
    except ValueError:
        return None


def summarize(ranks):
    n = len(ranks)
    out = {f"R@{k}": sum(1 for r in ranks if r and r <= k) / n for k in KS}
    out["MRR@10"] = sum(1.0 / r for r in ranks if r and r <= 10) / n
    return out


def lat_stats(xs):
    xs = sorted(xs)
    return {"mean": statistics.fmean(xs) * 1000, "p50": xs[len(xs) // 2] * 1000,
            "p95": xs[int(len(xs) * 0.95)] * 1000, "p99": xs[min(len(xs) - 1, int(len(xs) * 0.99))] * 1000}


# SQuAD official normalization
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common_toks = collections.Counter(p) & collections.Counter(g)
    same = sum(common_toks.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def strip_citations(ans):
    ans = re.sub(r"\[\d+\](\[\d+\])*", "", ans)
    return ans.strip().strip(".").strip()


# -------------------------------------------------------------------- hardware
def hardware():
    cpu = platform.processor()
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    ram = None
    try:
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        ram = round(m.ullTotalPhys / 2**30)
    except Exception:
        pass
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "ram_gb": ram,
            "os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "python": platform.python_version()}


# ---------------------------------------------------------------- retrieval eval
def eval_retrieval(conn, questions, qvecs, args):
    ranks = {m: [] for m in ("vector", "bm25", "hybrid")}
    lat = {m: [] for m in ranks}
    per_q = []
    pc = time.perf_counter
    # warm-up (page cache, graph) - not timed
    for (qid, text, _, gold), qv in list(zip(questions, qvecs))[:50]:
        common.hybrid_search(conn, text, qv, 10)
    t_start = pc()
    for i, ((qid, text, _, gold), qv) in enumerate(zip(questions, qvecs)):
        t0 = pc(); v = common.vector_search(conn, qv, 10, ef=args.ef); t1 = pc()
        b = common.bm25_search(conn, text, 10); t2 = pc()
        h = common.hybrid_search(conn, text, qv, 10, depth=args.depth); t3 = pc()
        lat["vector"].append(t1 - t0); lat["bm25"].append(t2 - t1); lat["hybrid"].append(t3 - t2)
        rv, rb, rh = (rank_of(gold, [x[0] for x in lst]) for lst in (v, b, h))
        ranks["vector"].append(rv); ranks["bm25"].append(rb); ranks["hybrid"].append(rh)
        per_q.append((qid, rv, rb, rh))
        if (i + 1) % 1000 == 0:
            print(f"[retrieval] {i + 1}/{len(questions)}  {(i + 1) / (pc() - t_start):.0f} q/s "
                  f"(all three methods)", flush=True)
    res = {m: {**summarize(ranks[m]), "latency_ms": lat_stats(lat[m])} for m in ranks}
    return res, per_q


def eval_ann(conn, questions, qvecs, n, efs):
    """Recall of HNSW top-10 vs exact (ef=0) top-10, plus gold-paragraph recall, per ef."""
    idx = sorted(random.Random(12345).sample(range(len(questions)), min(n, len(questions))))
    exact, t_exact = [], []
    for i in idx:
        t0 = time.perf_counter()
        exact.append([r[0] for r in common.vector_search(conn, qvecs[i], 10, ef=0)])
        t_exact.append(time.perf_counter() - t0)
    gold_exact = [rank_of(questions[i][3], exact[j]) for j, i in enumerate(idx)]
    rows = [{"ef": "exact (0)", "ann_recall@10": 1.0, **summarize(gold_exact),
             "latency_ms": lat_stats(t_exact)}]
    for ef in efs:
        overlap, ts, gold = [], [], []
        for j, i in enumerate(idx):
            t0 = time.perf_counter()
            got = [r[0] for r in common.vector_search(conn, qvecs[i], 10, ef=ef)]
            ts.append(time.perf_counter() - t0)
            overlap.append(len(set(got) & set(exact[j])) / max(1, len(exact[j])))
            gold.append(rank_of(questions[i][3], got))
        rows.append({"ef": ef, "ann_recall@10": statistics.fmean(overlap), **summarize(gold),
                     "latency_ms": lat_stats(ts)})
        print(f"[ann] ef={ef}: recall@10 vs exact {rows[-1]['ann_recall@10']:.4f}, "
              f"p50 {rows[-1]['latency_ms']['p50']:.2f} ms", flush=True)
    return {"n": len(idx), "rows": rows}


# ------------------------------------------------------------------ answer eval
def eval_answers(conn, questions, qvecs, args):
    import anthropic
    from ask import generate

    rng = random.Random(args.seed + 1)
    idx = rng.sample(range(len(questions)), min(args.answer_sample, len(questions)))
    jobs = []
    for i in idx:
        qid, text, golds, gold_pid = questions[i]
        hits = common.hybrid_search(conn, text, qvecs[i], args.answer_k, depth=args.depth)
        rows = common.fetch_passages(conn, [h[0] for h in hits])
        jobs.append((qid, text, json.loads(golds), gold_pid, [rows[h[0]] for h in hits]))
    client = anthropic.Anthropic(max_retries=6)

    def run(job):
        qid, text, golds, gold_pid, passages = job
        t0 = time.perf_counter()
        try:
            ans, usage = generate(text, passages, model=args.model, short=True, client=client)
            tok = (usage.input_tokens, usage.output_tokens)
        except anthropic.APIError as e:
            ans, tok = f"[error: {e.__class__.__name__}]", (0, 0)
        return qid, text, golds, gold_pid in [p[0] for p in passages], ans, tok, time.perf_counter() - t0

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        results = list(ex.map(run, jobs))
    errors = sum(1 for r in results if r[4].startswith("[error"))
    if errors == len(results):
        print(f"[answers] all {errors} requests failed (first: {results[0][4]}) - skipping answer eval")
        return None
    em, f1, em_hit, f1_hit, samples = [], [], [], [], []
    for qid, text, golds, hit, ans, tok, dt in results:
        pred = strip_citations(ans)
        e = max(float(normalize_answer(pred) == normalize_answer(g)) for g in golds)
        f = max(f1_score(pred, g) for g in golds)
        em.append(e); f1.append(f)
        if hit:
            em_hit.append(e); f1_hit.append(f)
        samples.append({"qid": qid, "question": text, "gold": golds, "pred": ans, "em": e, "f1": f,
                        "gold_passage_retrieved": hit})
    return {
        "model": args.model, "n": len(results), "errors": errors, "k": args.answer_k,
        "EM": statistics.fmean(em), "F1": statistics.fmean(f1),
        "retrieval_hit_rate": len(em_hit) / len(results),
        "EM_when_gold_retrieved": statistics.fmean(em_hit) if em_hit else None,
        "F1_when_gold_retrieved": statistics.fmean(f1_hit) if f1_hit else None,
        "input_tokens": sum(r[5][0] for r in results), "output_tokens": sum(r[5][1] for r in results),
        "latency_s": lat_stats([r[6] for r in results]), "samples": samples[:20],
    }


# ---------------------------------------------------------------------- report
def write_results(path, info, res, ann, answers, args, cmdline):
    m = info["meta"]
    L = []
    L.append("# VecLite RAG demo - results\n")
    L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `examples/rag/eval.py`. "
             "Everything (passages, FTS5 index, VecLite HNSW index, questions) lives in one SQLite file.\n")
    L.append("## Setup\n")
    L.append("| | |\n|---|---|")
    total = int(m["squad_passages"]) + int(m["wiki_passages"])
    L.append(f"| Corpus | {total:,} passages: {int(m['squad_passages']):,} unique SQuAD v1.1 dev paragraphs "
             f"+ {int(m['wiki_passages']):,} Simple English Wikipedia (20231101) distractor passages "
             f"from {int(m['wiki_articles']):,} articles; avg {m['avg_words']} words/passage |")
    L.append(f"| Questions | {res['n']:,} SQuAD v1.1 dev questions"
             f"{' (random sample, seed ' + str(args.seed) + ')' if args.sample else ' (all)'} |")
    L.append(f"| Embedding model | `{m['model']}` (384-d, fastembed / ONNX Runtime, CPU) |")
    L.append(f"| Vector index | VecLite `metric=cosine, M={m.get('index_M')}, ef_construction="
             f"{m.get('index_ef_construction')}`, query ef={args.ef or 64} (k=10), quant=none |")
    L.append("| BM25 | SQLite FTS5, `porter unicode61` tokenizer, bm25(title x2, text x1), query = OR of non-stopword terms |")
    L.append(f"| Hybrid | reciprocal rank fusion (c=60) of vector top-{args.depth} and BM25 top-{args.depth} |")
    L.append(f"| Database | {info['db_mb']:.0f} MB single file (`data/rag/{info['db_name']}`) |")
    hw = info["hardware"]
    L.append(f"| Hardware | {hw['cpu']}, {hw['logical_cpus']} logical CPUs, {hw['ram_gb']} GB RAM, "
             f"{hw['os']}; CPU shared with other workloads during the runs |")
    L.append(f"| Software | Python {hw['python']}, SQLite {info['sqlite']}, VecLite {info['veclite']} "
             f"({info['simd']}) |\n")

    L.append("## Retrieval quality (gold SQuAD paragraph among the top k)\n")
    L.append("| Method | Recall@1 | Recall@5 | Recall@10 | MRR@10 | mean ms | p50 ms | p95 ms |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name in ("vector", "bm25", "hybrid"):
        r = res[name]; lt = r["latency_ms"]
        label = {"vector": "Vector (VecLite HNSW)", "bm25": "BM25 (FTS5)", "hybrid": "Hybrid (RRF)"}[name]
        L.append(f"| {label} | {r['R@1']:.3f} | {r['R@5']:.3f} | {r['R@10']:.3f} | {r['MRR@10']:.3f} | "
                 f"{lt['mean']:.2f} | {lt['p50']:.2f} | {lt['p95']:.2f} |")
    L.append("")
    L.append(f"Latency is search only, single-threaded, warm cache; query embedding is separate: "
             f"{info['embed_query_ms']['p50']:.1f} ms p50 / {info['embed_query_ms']['p95']:.1f} ms p95 per "
             f"single query (batched: {info['embed_batch_qps']:.0f} queries/s). Hybrid latency includes both "
             f"searches at depth {args.depth} plus fusion.\n")

    if ann:
        L.append(f"## Approximate vs exact vector search ({ann['n']:,} random questions)\n")
        L.append("`ann_recall@10` = overlap of HNSW top-10 with the exact brute-force top-10 (`ef = 0`).\n")
        L.append("| ef | ann recall@10 | Recall@1 | Recall@10 | MRR@10 | p50 ms | p95 ms |")
        L.append("|---|---|---|---|---|---|---|")
        for r in ann["rows"]:
            L.append(f"| {r['ef']} | {r['ann_recall@10']:.4f} | {r['R@1']:.3f} | {r['R@10']:.3f} | "
                     f"{r['MRR@10']:.3f} | {r['latency_ms']['p50']:.2f} | {r['latency_ms']['p95']:.2f} |")
        L.append("")

    L.append("## Answer quality\n")
    if answers:
        a = answers
        L.append(f"`{a['model']}`, hybrid top-{a['k']} passages, short extractive answers, "
                 f"{a['n']} random questions ({a['errors']} API errors).\n")
        L.append("| Exact match | Token F1 | Gold paragraph retrieved | EM when retrieved | F1 when retrieved | p50 s |")
        L.append("|---|---|---|---|---|---|")
        L.append(f"| {a['EM']:.3f} | {a['F1']:.3f} | {a['retrieval_hit_rate']:.3f} | "
                 f"{a['EM_when_gold_retrieved'] or 0:.3f} | {a['F1_when_gold_retrieved'] or 0:.3f} | "
                 f"{a['latency_s']['p50'] / 1000:.2f} |\n")
        L.append(f"Tokens: {a['input_tokens']:,} input, {a['output_tokens']:,} output.\n")
    else:
        L.append("Not run: `ANTHROPIC_API_KEY` was not set in the environment. Set it and rerun "
                 "`python eval.py --answer-sample 200` to add exact match / token F1 against the SQuAD "
                 "gold answers.\n")

    L.append("## Ingest timing\n")
    L.append("| Step | Time |\n|---|---|")
    L.append(f"| Parse SQuAD + chunk Wikipedia + insert passages | {float(m['corpus_seconds']):.1f} s |")
    L.append(f"| FTS5 index build | {float(m['fts_seconds']):.1f} s |")
    es = float(m["embed_seconds"])
    L.append(f"| Embed {total:,} passages (CPU, shared) | {es / 60:.1f} min ({total / es:.1f} passages/s) |")
    L.append(f"| VecLite index build ({total:,} x 384-d, one transaction) | {float(m['index_seconds']):.1f} s "
             f"(row insert {float(m['index_insert_seconds']):.1f} s, graph build at COMMIT "
             f"{float(m['index_seconds']) - float(m['index_insert_seconds']):.1f} s) |")
    L.append(f"| Retrieval eval run ({res['n']:,} questions x 3 methods) | {info['eval_seconds'] / 60:.1f} min |\n")

    L.append("## Commands\n")
    L.append("```powershell")
    L.append("python ingest.py --distractors " + str(m["wiki_passages"]))
    L.append(cmdline)
    L.append("```\n")
    L.append("## Notes\n")
    L.append("- Ground truth is paragraph-level: a question counts as a hit only if its own SQuAD paragraph "
             "is retrieved. Other passages (including Simple Wikipedia ones) can also contain the answer, so "
             "these recall numbers are a lower bound on how often a useful passage is retrieved.")
    L.append("- Simple Wikipedia articles whose title equals a SQuAD dev article title were excluded from the "
             "distractor set; other topical overlap remains.")
    L.append("- SQuAD questions were written by annotators looking at the paragraph, so they share many words "
             "with it; this favors BM25 more than real user queries would.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(common.DEFAULT_DB))
    ap.add_argument("--sample", type=int, default=0, help="evaluate a random sample (0 = all questions)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ef", type=int, default=None, help="HNSW ef for the vector method (default: table default 64)")
    ap.add_argument("--depth", type=int, default=50, help="candidates per method fed into RRF")
    ap.add_argument("--exact-sample", type=int, default=1000, help="questions for the ANN-vs-exact check (0 = skip)")
    ap.add_argument("--ef-sweep", default="10,16,32,64,128,256")
    ap.add_argument("--answer-sample", type=int, default=200)
    ap.add_argument("--answer-k", type=int, default=5)
    ap.add_argument("--model", default="claude-haiku-5-5", help="Claude model for the answer eval")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--results", default=str(HERE / "RESULTS.md"))
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    cmdline = "python eval.py " + " ".join(sys.argv[1:])

    conn = common.connect(args.db)
    if not common.get_meta(conn, "index_seconds"):
        sys.exit("index not built yet - finish ingest.py first")
    questions = conn.execute("SELECT qid, question, answers, passage_id FROM questions ORDER BY rowid").fetchall()
    if args.sample:
        questions = random.Random(args.seed).sample(questions, min(args.sample, len(questions)))
    model = common.get_meta(conn, "model")
    print(f"[eval] {len(questions)} questions, model {model}", flush=True)
    emb = Embedder(model)

    t0 = time.perf_counter()
    qvecs = emb.embed_queries([q[1] for q in questions])
    batch_qps = len(questions) / (time.perf_counter() - t0)
    single = []
    for q in questions[:200]:
        t1 = time.perf_counter(); emb.embed_queries([q[1]]); single.append(time.perf_counter() - t1)
    print(f"[eval] embedded queries: {batch_qps:.0f} q/s batched, "
          f"{statistics.median(single) * 1000:.1f} ms single", flush=True)

    t0 = time.perf_counter()
    res, per_q = eval_retrieval(conn, questions, qvecs, args)
    eval_seconds = time.perf_counter() - t0
    res["n"] = len(questions)
    for name in ("vector", "bm25", "hybrid"):
        r = res[name]
        print(f"[retrieval] {name:7s} R@1 {r['R@1']:.3f}  R@5 {r['R@5']:.3f}  R@10 {r['R@10']:.3f}  "
              f"MRR {r['MRR@10']:.3f}  p50 {r['latency_ms']['p50']:.2f} ms", flush=True)

    ann = None
    if args.exact_sample:
        efs = [int(x) for x in args.ef_sweep.split(",") if x]
        ann = eval_ann(conn, questions, qvecs, args.exact_sample, efs)

    answers = None
    if args.answer_sample and os.environ.get("ANTHROPIC_API_KEY"):
        print(f"[answers] generating {args.answer_sample} answers with {args.model} ...", flush=True)
        answers = eval_answers(conn, questions, qvecs, args)
        if answers:
            print(f"[answers] EM {answers['EM']:.3f}  F1 {answers['F1']:.3f}", flush=True)
    elif args.answer_sample:
        print("[answers] ANTHROPIC_API_KEY not set - skipping the answer-quality eval "
              "(retrieval metrics above are complete)")

    info = {
        "meta": dict(conn.execute("SELECT key, value FROM rag_meta").fetchall()),
        "hardware": hardware(),
        "db_mb": Path(args.db).stat().st_size / 2**20, "db_name": Path(args.db).name,
        "sqlite": conn.execute("SELECT sqlite_version()").fetchone()[0],
        "veclite": conn.execute("SELECT veclite_version()").fetchone()[0],
        "simd": conn.execute("SELECT veclite_simd()").fetchone()[0],
        "embed_query_ms": lat_stats(single), "embed_batch_qps": batch_qps,
        "eval_seconds": eval_seconds,
    }
    out_json = common.DATA_DIR / "eval_results.json"
    out_json.write_text(json.dumps({"info": info, "retrieval": res, "ann": ann, "answers": answers,
                                    "args": vars(args)}, indent=2), encoding="utf-8")
    print(f"[eval] raw results: {out_json}")
    if not args.no_write:
        write_results(Path(args.results), info, res, ann, answers, args, cmdline)
        print(f"[eval] wrote {args.results}")


if __name__ == "__main__":
    main()
