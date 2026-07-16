#!/usr/bin/env bash
# Detached decode-matrix bench for the Inkling endpoint. THE tool = llm_decode_bench.py
# (never hand-roll benches — prefix-cache pollution gives bogus numbers).
# Usage:  ./bench-inkling.sh <tag> [extra llm_decode_bench.py args…]
#   e.g.  ./bench-inkling.sh dflash-c1        --concurrency 1 --contexts 0,32k,128k
#         ./bench-inkling.sh spec-off  (after SPEC=off restart)
# Results JSON + log land in /opt/models/inkling-service/bench/<tag>-<ts>/.
set -euo pipefail
tag="${1:?usage: bench-inkling.sh <tag> [extra args]}"; shift || true
ts=$(date +%Y%m%d-%H%M%S)
outdir="/opt/models/inkling-service/bench/${tag}-${ts}"
mkdir -p "$outdir"
cd "$outdir"   # tool writes benchmark_results.json into CWD
nohup python3 /home/tom/llm-inference-bench/llm_decode_bench.py \
  --host localhost --port 8001 \
  --contexts "${CONTEXTS:-0,16k,32k,64k,128k}" \
  --concurrency "${CONCURRENCY:-1,4,16,32}" \
  --duration "${DURATION:-30}" \
  "$@" > bench.log 2>&1 &
echo "detached pid $! -> $outdir/bench.log"
