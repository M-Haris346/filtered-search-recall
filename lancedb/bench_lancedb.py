"""Filtered vector search recall in LanceDB for users with different shares of one table.

Context: agno #11315 and crewAI #8650 applied the metadata filter after the top-k.
This measures what each query style returns against the exact answer.

Variants (k=60, IVF_PQ index, cosine):
  postfilter        .where(f, prefilter=False)   filter applied after the ANN top-k
  prefilter         .where(f)                    LanceDB default
  prefilter+refine  .where(f).refine_factor(10)  re-rank PQ candidates with full vectors
  prefilter+probes  .where(f).nprobes(64)        probe more IVF partitions
Ground truth: .where(f).bypass_vector_index()  (exact, flat scan inside the filter)
"""

from __future__ import annotations

import json
import shutil
import statistics
import time

import lancedb
import numpy as np
import pyarrow as pa

DIMS, TOP_K, QUERIES, SEED = 64, 60, 20, 11315
USERS = {"u_30pct": 60_000, "u_10pct": 20_000, "u_1pct": 2_000, "u_0.1pct": 200}
FILLER_USERS, FILLER_ROWS = 589, 200
PATH = "/tmp/lancedb_bench"


def make_data(rng):
    owners = []
    for u, n in USERS.items():
        owners += [u] * n
    for i in range(FILLER_USERS):
        owners += [f"filler_{i:03d}"] * FILLER_ROWS
    vecs = rng.normal(size=(len(owners), DIMS)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return owners, vecs


def main() -> None:
    rng = np.random.default_rng(SEED)
    owners, vecs = make_data(rng)
    queries = rng.normal(size=(QUERIES, DIMS)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    shutil.rmtree(PATH, ignore_errors=True)
    db = lancedb.connect(PATH)
    table = db.create_table("memories", pa.table({
        "id": pa.array(range(len(owners)), pa.int64()),
        "user_id": pa.array(owners, pa.string()),
        "vector": pa.FixedSizeListArray.from_arrays(pa.array(vecs.ravel()), DIMS),
    }))
    t0 = time.time()
    table.create_index(metric="cosine", index_type="IVF_PQ", num_partitions=256, num_sub_vectors=16)
    print(f"lancedb {lancedb.__version__}; rows {len(owners):,}; dims {DIMS}; k {TOP_K}; "
          f"IVF_PQ 256 partitions (built in {time.time() - t0:.0f}s)\n")

    def run(q, f, style):
        b = table.search(q).distance_type("cosine").limit(TOP_K)
        if style == "postfilter":
            b = b.where(f, prefilter=False)
        elif style == "exact":
            b = b.where(f).bypass_vector_index()
        else:
            b = b.where(f)
            if style == "prefilter+refine":
                b = b.refine_factor(10)
            elif style == "prefilter+probes":
                b = b.nprobes(64)
        return b.select(["id"]).to_list()

    styles = ["postfilter", "prefilter", "prefilter+refine", "prefilter+probes"]
    rows = []
    # Baseline: the same index with no filter, to separate PQ approximation error from filter effects.
    base = []
    for q in queries:
        approx = {r["id"] for r in table.search(q).distance_type("cosine").limit(TOP_K).select(["id"]).to_list()}
        exact_all = {r["id"] for r in table.search(q).distance_type("cosine").limit(TOP_K).bypass_vector_index().select(["id"]).to_list()}
        base.append(len(approx & exact_all) / TOP_K)
    print(f"no filter (whole table)  recall {statistics.mean(base) * 100:5.1f}%  <- index approximation alone\n")
    rows.append(dict(user="(no filter)", style="index only", returned=TOP_K, recall_pct=statistics.mean(base) * 100, p50_ms=None))
    for u in USERS:
        f = f"user_id = '{u}'"
        exact = [{r["id"] for r in run(q, f, "exact")} for q in queries]
        for s in styles:
            got, lat = [], []
            for q in queries:
                t = time.perf_counter()
                got.append({r["id"] for r in run(q, f, s)})
                lat.append((time.perf_counter() - t) * 1000)
            ret = statistics.mean(len(g) for g in got)
            rec = statistics.mean(len(g & e) / len(e) for g, e in zip(got, exact)) * 100
            rows.append(dict(user=u, style=s, returned=ret, recall_pct=rec, p50_ms=statistics.median(lat)))
            print(f"{u:9s} {s:17s} returned {ret:5.1f}/{TOP_K}  recall {rec:5.1f}%  p50 {statistics.median(lat):6.1f} ms")
        print()
    json.dump(rows, open("results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
