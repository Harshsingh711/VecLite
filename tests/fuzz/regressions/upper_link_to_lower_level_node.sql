.dbconfig defensive off
-- Bug: load()/import_end() accepts an upper-level link to a node whose own
-- level is lower; greedy()/search_layer() then call links(id, level) on a
-- node with no upper lists -> null/out-of-bounds read (segfault).
CREATE VIRTUAL TABLE t USING veclite(embedding float[2], M=2);
INSERT INTO t(rowid, embedding) VALUES (1, '[0,0]'), (2, '[1,0]'), (3, '[0,1]');
-- node 0: level 1; level-0 links {1,2}; level-1 links {1}  (node 1 is level 0)
UPDATE t_graph SET level = 1, links = X'0200000001000000020000000100000001000000' WHERE node = 0;
UPDATE t_graph SET level = 0, links = X'020000000000000002000000' WHERE node = 1;
UPDATE t_graph SET level = 0, links = X'020000000000000001000000' WHERE node = 2;
UPDATE t_meta SET v = 0 WHERE k = 'entry';
UPDATE t_meta SET v = 1 WHERE k = 'max_level';
UPDATE t_meta SET v = v + 1 WHERE k = 'gen';
SELECT rowid, distance FROM t WHERE embedding MATCH '[0.9,0]' AND k = 2;  -- loads the graph (small tables use brute force, no crash yet)
INSERT INTO t(rowid, embedding) VALUES (4, '[0.95,0]');          -- insert() walks the graph: crash at COMMIT (xSync)
