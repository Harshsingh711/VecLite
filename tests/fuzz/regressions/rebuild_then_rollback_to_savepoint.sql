-- Bug (found by tests/stress/crash_stress): the 'rebuild' command clears
-- vt->pending, but savepoint marks taken earlier in the transaction still
-- refer to the old pending list. ROLLBACK TO such a savepoint unloads the
-- index (apply_epoch changed) and the next load() replays only what is left
-- in pending, so changes made before the savepoint are lost from the index.
-- The count-based consistency check in load() cannot see count-neutral
-- changes (rowid changes, vector updates), so the stale graph is committed:
-- With a quantized table load() also cannot see that a live node's rid is
-- gone from t_data (t_graph.vec holds the codes, so the LEFT JOIN does not
-- produce NULL), so the stale graph is committed: KNN returns a rowid that no
-- longer exists and never finds the moved row, also from new connections.
-- (With quant=none the missing row makes load() rebuild, which hides it.)
CREATE VIRTUAL TABLE t USING veclite(embedding float[2], quant=sq8, train_size=256);
WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 300)
INSERT INTO t(rowid, embedding) SELECT i, '[' || i || ',' || (i % 17) || ']' FROM n;
BEGIN;
UPDATE t SET rowid = 1000 WHERE rowid = 1;
SAVEPOINT a;
INSERT INTO t(t) VALUES ('rebuild');
ROLLBACK TO a;
COMMIT;
SELECT 'live graph nodes for rid 1 / 1000:', (SELECT count(*) FROM t_graph WHERE flags = 0 AND rid = 1),
       (SELECT count(*) FROM t_graph WHERE flags = 0 AND rid = 1000);   -- expected 0 / 1
SELECT 'knn:', rowid, distance FROM t WHERE embedding MATCH '[1,1]' AND k = 2 AND ef = 0;
-- expected rowid 1000 (its vector is [1,1], distance 0) first; it is never found
-- (the stale node still has rid 1, which re-ranking cannot read and skips)
