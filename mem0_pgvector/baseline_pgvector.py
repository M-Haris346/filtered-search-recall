"""Separate HNSW approximation error from filter starvation.

Runs against the table bench_mem0.py already loaded (bench_pr7607_it). For each
ef_search value, measures recall@k for (a) no filter and (b) the u_10pct scope
with hnsw.iterative_scan = strict_order. Ground truth is exact (index scans off).
"""

import os
import statistics

import numpy as np
import psycopg

DIMS, TOP_K, QUERIES, SEED = 64, 60, 20, 7
TABLE = "bench_pr7607_it"
DSN = f"host=127.0.0.1 dbname=mem0bench user=postgres password={os.environ['PGPASSWORD']}"


def lit(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def ids(cur, sql: str, params: tuple) -> set:
    cur.execute(sql, params)
    return {r[0] for r in cur.fetchall()}


def main() -> None:
    rng = np.random.default_rng(SEED + 1)
    queries = rng.normal(size=(QUERIES, DIMS)).astype(np.float32)
    where = "WHERE payload->>'user_id' = 'u_10pct'"
    with psycopg.connect(DSN, autocommit=False) as conn, conn.cursor() as cur:
        for ef in (64, 200, 400):
            for label, filt, it in (("no filter", "", "off"), ("u_10pct + iterative", where, "strict_order")):
                recalls = []
                for q in queries:
                    sql = f"SELECT id FROM {TABLE} {filt} ORDER BY vector <=> %s::vector LIMIT {TOP_K}"
                    cur.execute("SET LOCAL enable_indexscan = off")
                    exact = ids(cur, sql, (lit(q),))
                    conn.rollback()
                    cur.execute(f"SET LOCAL hnsw.ef_search = {ef}")
                    cur.execute(f"SET LOCAL hnsw.iterative_scan = {it}")
                    got = ids(cur, sql, (lit(q),))
                    conn.rollback()
                    recalls.append(len(got & exact) / TOP_K)
                print(f"ef_search {ef:>3}  {label:<20}  recall {statistics.mean(recalls) * 100:5.1f}%")


if __name__ == "__main__":
    main()
