# filtered-search-recall

Small, reproducible benchmarks for one failure mode in agent memory and RAG stores:
**a filtered vector search returns fewer than `k` results, or the wrong ones, when the filter
is applied after the approximate-nearest-neighbour (ANN) step.**

A memory layer that scopes search by `user_id` / `agent_id` / `tenant_id` hits this as soon as
one scope is a small share of a shared table. The user then gets 0 to 15 of the 60 memories
asked for, without any error.

Two stores are measured on the same data shape:

| Folder | Store | Question |
|---|---|---|
| [`mem0_pgvector/`](mem0_pgvector/) | mem0 `PGVector` (Postgres + pgvector HNSW) | Does the fix proposed in mem0 PR #7607 (for issue #7598) return `k` results, and what is still missing? |
| [`lancedb/`](lancedb/) | LanceDB IVF_PQ | How do postfilter, prefilter and `refine_factor` compare against the exact answer? |

## Data shape (both benchmarks)

- 200,000 rows, 64-dim vectors, cosine distance, `k = 60` (mem0 issue #7598 notes the store is asked for 60 candidates).
- Four measured scopes own 30 %, 10 %, 1 % and 0.1 % of the table. The other 117,800 rows belong to 589 small filler scopes.
- 20 queries per scope. **Ground truth is exact**: the true top-60 inside the scope, computed with the ANN index disabled.
- `returned` = mean rows returned (of 60). `recall` = |returned ∩ exact top-60| / 60.

**Caveat, read first:** vectors are i.i.d. Gaussian. That is the hardest case for any ANN index,
so *absolute* recall is low even with no filter (see the baselines below). These numbers compare
filter strategies on the same index. They do not predict recall on real embeddings, which have structure.
One machine, one run per configuration, PostgreSQL 16.15, pgvector 0.8.1, LanceDB 0.42.0.

## Results: mem0 + pgvector

Variants, each in its own table with the indexes its own `create_col()` builds:

- `main`: mem0 `main` @ `cae3d8c` (2026-11-27).
- `pr7607`: [mem0 PR #7607](https://github.com/mem0ai/mem0/pull/7607) @ `0ea76f3`. Adds btree indexes on the scope keys, inlines filter keys as literals, and sets `hnsw.ef_search = max(top_k, 64)`.
- `pr7607+it`: PR #7607 plus one line, `set_config('hnsw.iterative_scan', 'strict_order', true)` (pgvector ≥ 0.8).

| Scope share | main | PR #7607 | PR #7607 + iterative_scan |
|---|---|---|---|
| 30 % | 15.2 / 60 | 23.5 / 60 | **60 / 60** |
| 10 % | 4.0 / 60 | 7.0 / 60 | **60 / 60** |
| 1 % | 0.3 / 60 | 36.3 / 60 | **60 / 60** |
| 0.1 % | 0.0 / 60 | **60 / 60** (exact) | **60 / 60** (exact) |

Rows returned (mean of 20 queries). Full output with recall and p50 latency: [`mem0_pgvector/results.txt`](mem0_pgvector/results.txt).

What the plans show (`EXPLAIN` is printed by the script):

1. **main**: every scope goes through the HNSW index scan, and the filter runs on the ~40 candidates the
   graph returns (pgvector default `hnsw.ef_search = 40`; main does not set it). Scope share × 40 ≈ rows returned: a 0.1 % user gets nothing.
2. **PR #7607** fixes the very selective scopes: with the btree index and literal keys, the planner
   picks the btree + exact sort for the 0.1 % user (100 % recall, ~1 ms). For mid-selectivity scopes it
   still picks the HNSW scan, and `ef_search = 64` caps the result at roughly 64 × share
   (30 % → 23.5, 10 % → 7.0).
3. **Adding `hnsw.iterative_scan`** makes the HNSW scan continue until 60 rows pass the filter. All scopes
   return 60. Recall for the 10 % scope then matches unfiltered HNSW recall at the same `ef_search`
   (table below), so the remaining loss is index approximation, not the filter.
   Cost in this run: p50 went from 3–8 ms to 13–20 ms for the mid-selectivity scopes.

Separating index error from filter error (`baseline_pgvector.py`, same table):

| `hnsw.ef_search` | no filter | 10 % scope + iterative_scan |
|---|---|---|
| 64 | 33.1 % | 34.6 % |
| 200 | 59.8 % | 48.6 % |
| 400 | 78.0 % | 63.5 % |

Not measured here: `relaxed_order`, `hnsw.max_scan_tuples` tuning, other scope distributions, concurrent load.

## Results: LanceDB

IVF_PQ, 256 partitions, 16 sub-vectors, cosine. Ground truth: `.where(f).bypass_vector_index()`.

| Scope share | postfilter (`prefilter=False`) | prefilter (default) | prefilter + `refine_factor(10)` |
|---|---|---|---|
| 30 % | 17.9 / 60, recall 23.8 % | 60 / 60, 51.8 % | 60 / 60, **85.2 %** |
| 10 % | 6.7 / 60, 10.5 % | 60 / 60, 52.6 % | 60 / 60, **82.0 %** |
| 1 % | 0.8 / 60, 1.3 % | 60 / 60, 55.9 % | 60 / 60, **71.3 %** |
| 0.1 % | 0.0 / 60, 0.0 % | 60 / 60, 55.8 % | 60 / 60, 56.2 % |

Unfiltered baseline on the same index: recall 48.5 %. Full output with latency: [`lancedb/results.txt`](lancedb/results.txt).

- **Postfilter starves exactly like main mem0 on pgvector.** Integrations that call `.where(..., prefilter=False)`
  or filter results in Python after `.limit(k)` get this behaviour.
- **Prefilter (LanceDB's default) always fills `k`.** Its recall is the PQ approximation, same as the unfiltered baseline.
- **`refine_factor` is the cheap recall fix for PQ**: re-ranking candidates with full vectors took recall from
  ~52 % to ~82–85 % for the larger scopes at about 2× latency (5 ms → 10–12 ms p50).
- Unexplained, not investigated: `.nprobes(64)` gave *lower* recall than the default (see `results.txt`).
  Do not read anything into that row until it is understood.

## Reproduce

Python 3.12+ and a local PostgreSQL 16+ with pgvector ≥ 0.8 (for `iterative_scan`).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# LanceDB (embedded, no server; about 2 minutes)
cd lancedb && python bench_lancedb.py && cd ..

# mem0 + pgvector
cd mem0_pgvector
./get_variants.sh                     # clones mem0, writes pgv_main.py / pgv_pr.py / pgv_pr_iter.py
pip install -e ./mem0                 # the variant modules import mem0's base classes
createdb mem0bench && psql -d mem0bench -c 'CREATE EXTENSION vector'
PGPASSWORD=... python bench_mem0.py   # PGHOST/PGUSER/PGDATABASE default to 127.0.0.1/postgres/mem0bench
PGPASSWORD=... python baseline_pgvector.py
```

Loading takes a few minutes per variant (200k rows + HNSW build). Tables are reused if they already hold data.

## Scope

This repository measures recall and row counts. It does not test the memory quality of mem0 or LanceDB
end to end, and it does not claim that PR #7607 is wrong: it fixes the selective case it targets.
The numbers above are from one run on one machine. If you get different results, please open an issue.

## License

MIT
