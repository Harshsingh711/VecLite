"""Crash safety: kill a writer process before / during COMMIT, then verify data and graph agree."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import veclite
from vl_util import blob, brute_ids, check_consistent, connect, create, knn, knn_ids

HERE = Path(__file__).resolve().parent
WORKER = HERE / "crash_worker.py"
DIM = 32
BASE = 2000


def _env(**extra):
    env = dict(os.environ, **extra)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(veclite.__file__).resolve().parent.parent), str(HERE)])
    env.setdefault("VECLITE_LIB", veclite.loadable_path())
    return env


def _spawn(db, mode, n, seed, journal, **env):
    return subprocess.Popen(
        [sys.executable, str(WORKER), db, mode, str(n), str(seed), journal],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_env(**env),
    )


def _make_base(path, journal):
    conn = connect(path)
    conn.execute(f"PRAGMA journal_mode={journal}")
    create(conn, "t", DIM, "tag text")
    data = np.random.default_rng(0).standard_normal((BASE, DIM)).astype(np.float32)
    conn.execute("BEGIN")
    conn.executemany("INSERT INTO t(rowid, embedding, tag) VALUES (?, ?, 'base')",
                     [(i + 1, blob(v)) for i, v in enumerate(data)])
    conn.execute("COMMIT")
    conn.close()
    return data


def _verify(path, allowed_counts):
    """Reopen and check: integrity, atomicity, data/graph agreement and query results."""
    conn = connect(path)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        n = conn.execute("SELECT count(*) FROM t").fetchone()[0]
        assert n in allowed_counts, (n, allowed_counts)
        tags = dict(conn.execute("SELECT tag, count(*) FROM t_data GROUP BY tag").fetchall())
        assert tags.get("base", 0) == BASE
        rows = conn.execute("SELECT id, vec FROM t_data ORDER BY id").fetchall()
        ids = np.array([r[0] for r in rows])
        mat = np.stack([np.frombuffer(r[1], dtype="<f4") for r in rows])
        inf = check_consistent(conn, "t")  # node_count - deleted == count(*), no orphan nodes
        live = set(int(i) for i in ids)
        rng = np.random.default_rng(11)
        for q in rng.standard_normal((10, DIM)).astype(np.float32):
            assert knn_ids(conn, "t", q, 10, ef=0) == brute_ids(mat, ids, q, 10, "l2")
            got = knn_ids(conn, "t", q, 10, ef=64)
            assert len(got) == 10 and set(got) <= live
        # the persisted graph was used (no silent rebuild needed) and stays usable for writes
        conn.execute("INSERT INTO t(rowid, embedding, tag) VALUES (?, ?, 'after')", (int(ids.max()) + 1, blob(mat[0])))
        assert int(ids.max()) + 1 in knn_ids(conn, "t", mat[0], 2)
        conn.execute("DELETE FROM t WHERE tag = 'after'")
        check_consistent(conn, "t")
        return n, inf
    finally:
        conn.close()


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_exit_before_commit(tmp_path, journal):
    db = str(tmp_path / "c.db")
    _make_base(db, journal)
    p = _spawn(db, "exit_before_commit", 3000, 1, journal)
    out, err = p.communicate(timeout=120)
    assert p.returncode == 3, err
    n, _ = _verify(db, {BASE})
    assert n == BASE


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_terminate_before_commit(tmp_path, journal):
    db = str(tmp_path / "c.db")
    _make_base(db, journal)
    p = _spawn(db, "hang_before_commit", 3000, 2, journal)
    line = p.stdout.readline().strip()
    assert line == "READY", p.stderr.read()
    p.kill()  # TerminateProcess on Windows, SIGKILL on POSIX
    p.wait(timeout=30)
    _verify(db, {BASE})


@pytest.mark.slow
@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_kill_during_large_commit(tmp_path, journal, report_timing):
    """Kill the writer at several points while COMMIT builds and writes the graph for a large batch."""
    n_new = 60_000
    # Measure how long the COMMIT takes so the kill points land inside it.
    db0 = str(tmp_path / "probe.db")
    _make_base(db0, journal)
    p = _spawn(db0, "commit", n_new, 5, journal)
    assert p.stdout.readline().strip() == "COMMITTING"
    t0 = time.perf_counter()
    assert p.stdout.readline().strip() == "DONE", p.stderr.read()
    commit_s = time.perf_counter() - t0
    p.wait(timeout=60)
    report_timing(f"commit of {n_new} x {DIM}d ({journal})", f"{commit_s:.2f}s")
    _verify(db0, {BASE + n_new})

    outcomes = []
    fractions = [0.0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.3]
    for i, frac in enumerate(fractions):
        db = str(tmp_path / f"k{i}.db")
        _make_base(db, journal)
        p = _spawn(db, "commit", n_new, 5, journal)
        assert p.stdout.readline().strip() == "COMMITTING", p.stderr.read()
        time.sleep(frac * commit_s)
        p.kill()
        out, _ = p.communicate(timeout=60)
        finished = "DONE" in out
        n, inf = _verify(db, {BASE, BASE + n_new})
        outcomes.append((frac, finished, n))
        if finished:
            assert n == BASE + n_new
    report_timing(f"kill-during-commit outcomes ({journal})",
                  ", ".join(f"{f:.2f}:{'done' if d else 'killed'}->{n}" for f, d, n in outcomes))
    # at least one kill must have landed inside COMMIT (otherwise the test proves nothing)
    assert any(not d for _, d, _ in outcomes)


def test_hot_journal_left_behind_is_recovered(tmp_path):
    """With a tiny page cache the killed writer has already overwritten db pages; the hot
    rollback journal must restore data and graph together on the next open."""
    db = str(tmp_path / "c.db")
    _make_base(db, "delete")
    size0 = os.path.getsize(db)
    p = _spawn(db, "hang_before_commit", 20000, 3, "delete", VL_CACHE_PAGES="20")
    assert p.stdout.readline().strip() == "READY", p.stderr.read()
    p.kill()
    p.wait(timeout=30)
    journal = Path(db + "-journal")
    assert journal.exists() and journal.stat().st_size > 0, "expected a hot journal"
    assert os.path.getsize(db) > size0  # uncommitted pages reached the file
    _verify(db, {BASE})
    assert not journal.exists() or journal.stat().st_size == 0
