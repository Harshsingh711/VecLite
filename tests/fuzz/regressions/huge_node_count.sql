.dbconfig defensive off
-- Bug: load() allocates node_count slots (import_begin -> grow) before
-- checking node_count against the rows of t_graph. A corrupt node_count makes
-- every query fail with "out of memory" (or allocate tens of GB on systems
-- with overcommit) instead of rebuilding from t_data.
CREATE VIRTUAL TABLE t USING veclite(embedding float[2]);
INSERT INTO t(rowid, embedding) VALUES (1, '[0,0]'), (2, '[1,0]');
UPDATE t_meta SET v = 4000000000 WHERE k = 'node_count';
UPDATE t_meta SET v = v + 1 WHERE k = 'gen';
SELECT rowid FROM t WHERE embedding MATCH '[0,0]' AND k = 1;
