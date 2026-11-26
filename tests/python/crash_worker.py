"""Subprocess used by test_crash.py. Not a test module.

usage: crash_worker.py DB MODE N SEED JOURNAL

MODE:
  exit_before_commit  BEGIN; write N rows (+ updates/deletes); query; os._exit() without COMMIT
  hang_before_commit  same, then print READY and sleep until killed
  commit              BEGIN; write N rows; print COMMITTING; COMMIT; print DONE
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vl_util import blob, connect  # noqa: E402


def main() -> None:
    db, mode, n, seed, journal = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    conn = connect(db)
    conn.execute(f"PRAGMA journal_mode={journal}")
    conn.execute("PRAGMA synchronous=FULL")
    if os.environ.get("VL_CACHE_PAGES"):  # tiny cache: dirty pages spill into the db file before COMMIT
        conn.execute(f"PRAGMA cache_size={int(os.environ['VL_CACHE_PAGES'])}")
    dim = int(conn.execute("SELECT v FROM t_meta WHERE k = 'dim'").fetchone()[0])
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n, dim)).astype(np.float32)
    start = int(conn.execute("SELECT coalesce(max(id), 0) FROM t_data").fetchone()[0]) + 1
    conn.execute("BEGIN")
    conn.executemany(
        "INSERT INTO t(rowid, embedding, tag) VALUES (?, ?, 'new')", [(start + i, blob(v)) for i, v in enumerate(data)]
    )
    if mode != "commit":
        conn.execute("DELETE FROM t WHERE rowid IN (1, 2, 3)")
        conn.execute("UPDATE t SET embedding = ? WHERE rowid = 4", (blob(data[0] * 3),))
        conn.execute("UPDATE t SET rowid = 999999 WHERE rowid = 5")
        # force the in-memory index to absorb the uncommitted writes
        conn.execute("SELECT rowid FROM t WHERE embedding MATCH ? AND k = 5", (blob(data[0]),)).fetchall()
    if mode == "exit_before_commit":
        sys.stdout.flush()
        os._exit(3)
    if mode == "hang_before_commit":
        print("READY", flush=True)
        while True:
            time.sleep(1)
    print("COMMITTING", flush=True)
    conn.execute("COMMIT")
    print("DONE", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
