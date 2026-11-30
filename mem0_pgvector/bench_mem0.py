"""Recall of mem0's PGVector.search() for users with different shares of one shared table.

Issue: https://github.com/mem0ai/mem0/issues/7598   Candidate fix: PR #7607

Variants (same data, separate tables so each gets its own create_col indexes):
  main      mem0 main (HEAD) pgvector.py
  pr7607    PR #7607 pgvector.py (scope btree indexes, literal filter keys, ef_search >= top_k)
  pr7607+it PR #7607 + hnsw.iterative_scan = strict_order (pgvector >= 0.8)

Ground truth is the exact top-k by cosine distance inside each user's own rows (SQL, ANN index off).
Usage: python bench_mem0.py   (env: PG*, see main())
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import statistics
import sys
import time
import uuid

import numpy as np
import psycopg

DIMS = 64
TOP_K = 60  # the overfetch Memory.search asks the store for, per #7598
QUERIES = 20
SEED = 7598

# user -> number of rows (total 200,000)
USERS = {"u_30pct": 60_000, "u_10pct": 20_000, "u_1pct": 2_000, "u_0.1pct": 200}
FILLER_USERS, FILLER_ROWS = 589, 200  # 117,800 rows spread over many small users

VARIANTS = {"main": "pgv_main.py", "pr7607": "pgv_pr.py", "pr7607+it": "pgv_pr_iter.py"}


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(f"bench_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_data(rng: np.random.Generator):
    owners: list[str] = []
    for u, n in USERS.items():
        owners += [u] * n
    for i in range(FILLER_USERS):
        owners += [f"filler_{i:03d}"] * FILLER_ROWS
    vecs = rng.normal(size=(len(owners), DIMS)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return np.array(owners), vecs


def copy_rows(conn, table: str, owners, vecs) -> None:
    buf = io.StringIO()
    for o, v in zip(owners, vecs):
        vec = "[" + ",".join(f"{x:.6f}" for x in v) + "]"
        payload = json.dumps({"user_id": str(o), "data": "x"}).replace("\\", "\\\\")
        buf.write(f"{uuid.uuid4()}\t{vec}\t{payload}\n")
    buf.seek(0)
    with conn.cursor() as cur, cur.copy(f"COPY {table} (id, vector, payload) FROM STDIN") as cp:
        while chunk := buf.read(1 << 20):
            cp.write(chunk)
    conn.commit()
    with conn.cursor() as cur:
        cur.execute(f"ANALYZE {table}")
    conn.commit()


def main() -> None:
    cfg = dict(dbname=os.environ.get("PGDATABASE", "mem0bench"), user=os.environ.get("PGUSER", "postgres"),
               password=os.environ["PGPASSWORD"], host=os.environ.get("PGHOST", "127.0.0.1"),
               port=int(os.environ.get("PGPORT", "5432")))
    rng = np.random.default_rng(SEED)
    owners, vecs = make_data(rng)
    queries = rng.normal(size=(QUERIES, DIMS)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    with psycopg.connect(**cfg) as conn:
        ver = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
    print(f"pgvector {ver}; rows {len(owners):,}; dims {DIMS}; top_k {TOP_K}; queries/user {QUERIES}\n")

    results = []
    for name, path in VARIANTS.items():
        mod = load_module(name.replace("+", "_"), path)
        table = f"bench_{name.replace('+', '_')}"
        store = mod.PGVector(dbname=cfg["dbname"], collection_name=table, embedding_model_dims=DIMS,
                             user=cfg["user"], password=cfg["password"], host=cfg["host"], port=cfg["port"],
                             diskann=False, hnsw=True)
        store._ensure_collection()  # create_col runs lazily; build the table + its indexes now
        with psycopg.connect(**cfg) as conn:
            if conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0:
                t0 = time.time()
                copy_rows(conn, table, owners, vecs)
                print(f"[{name}] loaded in {time.time() - t0:.0f}s")
        for u in USERS:
            returned, recalls, lat = [], [], []
            for qi, q in enumerate(queries):
                qv = q.tolist()
                t0 = time.perf_counter()
                out = store.search(query="", vectors=qv, top_k=TOP_K, filters={"user_id": u})
                lat.append((time.perf_counter() - t0) * 1000)
                with psycopg.connect(**cfg) as conn, conn.cursor() as cur:
                    cur.execute("SET enable_indexscan = off")  # exact answer: no ANN index
                    cur.execute(
                        f"SELECT id::text FROM {table} WHERE payload->>'user_id' = %s "
                        f"ORDER BY vector <=> %s::vector LIMIT %s", (u, str(qv), TOP_K))
                    exact = {r[0] for r in cur.fetchall()}
                got = {o.id for o in out}
                returned.append(len(out))
                recalls.append(len(got & exact) / len(exact))
            results.append((name, u, statistics.mean(returned), statistics.mean(recalls) * 100,
                            statistics.median(lat)))
            print(f"{name:10s} {u:9s} returned {statistics.mean(returned):5.1f}/{TOP_K}  "
                  f"recall {statistics.mean(recalls) * 100:5.1f}%  p50 {statistics.median(lat):6.1f} ms")
        with psycopg.connect(**cfg) as conn:
            for u in ("u_10pct", "u_0.1pct"):
                plan = conn.execute(
                    f"EXPLAIN SELECT id FROM {table} WHERE payload->>'user_id' = '{u}' "
                    f"ORDER BY vector <=> %s::vector LIMIT {TOP_K}", (str(queries[0].tolist()),)).fetchall()
                print(f"   plan[{u}]: " + " | ".join(r[0].strip() for r in plan[:3]))
        print()

    with open("results.json", "w") as f:
        json.dump([dict(variant=a, user=b, returned=c, recall_pct=d, p50_ms=e) for a, b, c, d, e in results], f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
