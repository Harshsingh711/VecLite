.dbconfig defensive off
-- Bug: with node_count = 0, import_end() does not validate entry/max_level,
-- so an empty index keeps entry_ = 5. The next add_batch() skips the
-- "first node" branch and inserts relative to node 5 -> heap overflow in
-- VectorStore::dist / Hnsw::links.
CREATE VIRTUAL TABLE t USING veclite(embedding float[2]);
UPDATE t_meta SET v = 5 WHERE k = 'entry';
UPDATE t_meta SET v = 2 WHERE k = 'max_level';
SELECT rowid FROM t WHERE embedding MATCH '[0,0]' AND k = 1;   -- loads the empty graph
INSERT INTO t(rowid, embedding) VALUES (1, '[0,0]');
SELECT rowid FROM t WHERE embedding MATCH '[0,0]' AND k = 1;   -- crash
