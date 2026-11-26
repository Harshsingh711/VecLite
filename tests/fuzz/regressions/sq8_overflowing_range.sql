-- Bug (UB, reachable with valid input): SQ8::train computes range = vmax - vmin
-- in float. For finite inputs like 3e38 and -3e38 the range overflows to inf,
-- scale = inf, and SQ8::encode computes (x - vmin) / scale = inf / inf = NaN,
-- then casts NaN to uint8_t (UBSan: float-cast-overflow). The same happens if
-- t_data holds non-finite floats (load_floats() does not check finiteness).
CREATE VIRTUAL TABLE s USING veclite(embedding float[2], quant=sq8, train_size=256);
WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 300)
INSERT INTO s(rowid, embedding) SELECT i, CASE WHEN i % 2 THEN '[3e38, 1]' ELSE '[-3e38, 2]' END FROM n;
SELECT rowid, distance FROM s WHERE embedding MATCH '[0, 0]' AND k = 3;
