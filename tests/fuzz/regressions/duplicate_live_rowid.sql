.dbconfig defensive off
-- Bug: load() only compares the number of live nodes with count(*) of t_data.
-- Two live nodes with the same rid pass the check: row 1 is returned twice and
-- row 3 can never be found (no rebuild happens).
CREATE VIRTUAL TABLE t USING veclite(embedding float[2], M=2);
INSERT INTO t(rowid, embedding) VALUES (1, '[0,0]'), (2, '[5,5]'), (3, '[0.1,0]');
UPDATE t_graph SET rid = 1 WHERE rid = 3;
UPDATE t_meta SET v = v + 1 WHERE k = 'gen';
SELECT rowid, distance FROM t WHERE embedding MATCH '[0,0]' AND k = 3;
SELECT rowid, distance FROM t WHERE embedding MATCH '[0,0]' AND k = 3 AND ef = 0;
