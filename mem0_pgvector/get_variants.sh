#!/usr/bin/env bash
# Writes the three pgvector.py variants compared by bench_mem0.py:
#   pgv_main.py      mem0 main
#   pgv_pr.py        mem0 PR #7607 (fix proposed for #7598)
#   pgv_pr_iter.py   PR #7607 + `hnsw.iterative_scan = strict_order` (pgvector >= 0.8)
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d mem0 ]; then
  git clone --depth 1 https://github.com/mem0ai/mem0 mem0
fi
git -C mem0 fetch --depth 5 origin pull/7607/head:pr-7607

git -C mem0 show HEAD:mem0/vector_stores/pgvector.py > pgv_main.py
git -C mem0 show pr-7607:mem0/vector_stores/pgvector.py > pgv_pr.py

python3 - <<'EOF'
s = open("pgv_pr.py").read()
old = '''                cur.execute(
                    "SELECT set_config('hnsw.ef_search', %s, true)",
                    (str(max(int(top_k or 0), 64)),),
                )
'''
assert old in s, "PR #7607 changed; update this patch"
new = old + '''                # pgvector 0.8+: keep scanning the HNSW graph until LIMIT rows pass the
                # scope filter, in exact distance order (bench variant).
                cur.execute("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
'''
open("pgv_pr_iter.py", "w").write(s.replace(old, new, 1))
EOF
echo "wrote pgv_main.py pgv_pr.py pgv_pr_iter.py"
