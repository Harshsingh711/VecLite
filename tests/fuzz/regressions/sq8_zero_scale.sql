.dbconfig defensive off
-- Bug (UB): SQ8::encode divides by scale and casts the result to uint8_t.
-- A scale of 0 (corrupt quantizer blob, or a training range below
-- 255 * FLT_TRUE_MIN that underflows) gives 0/0 = NaN -> float->uint8 cast UB
-- (UBSan: float-cast-overflow).
CREATE VIRTUAL TABLE s USING veclite(embedding float[2], quant=sq8, train_size=256);
WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 300)
INSERT INTO s(rowid, embedding) SELECT i, '[' || (i % 7) || ',' || (i % 3) || ']' FROM n;
-- magic "VSQ8", dim 2, vmin {0,0}, scale {0,0}
UPDATE s_meta SET v = X'565351380200000000000000000000000000000000000000' WHERE k = 'quantizer';
UPDATE s_meta SET v = v + 1 WHERE k = 'gen';
SELECT rowid FROM s WHERE embedding MATCH '[0,0]' AND k = 1;
INSERT INTO s(rowid, embedding) VALUES (1000, '[0,0]');
SELECT rowid FROM s WHERE embedding MATCH '[0,0]' AND k = 1;
