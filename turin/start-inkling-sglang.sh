#!/usr/bin/env bash
# Inkling-NVFP4 + DFlash — SGLang, official image lmsysorg/sglang:inkling-cu13.
# Working doc: /opt/models/inkling-service/README.md (flag rationale + sm120 fallback table).
# Manual run:   DETACH=1 ./start-inkling-sglang.sh   -> http://localhost:8001
# Service run:  sudo systemctl start inkling-sglang  (Conflicts= stops mimo-vllm first)
set -euo pipefail

name="${NAME:-inkling-sglang}"
image="${IMAGE:-local/inkling-sglang:cu13-20260716-ffmpeg}"  # pinned upstream image + FFmpeg 6 for TorchCodec audio
# Port 8001 = THE turin LLM endpoint (convention: other machines point here; alias "turin").
# Safe to share with mimo-vllm: Conflicts= makes them mutually exclusive. 8002 = nginx.
port="${PORT:-8001}"

# TP8 = the same 8 GPUs mimo-vllm uses (4x NUMA0: 01,11,61,71 + 4x NUMA1: 81,93,94,E1;
# 93/94 sit behind the CP-0551 switch). Spare F1/GPU-b90c2949 (vieneu-tts) stays out.
# UUID string verbatim from start-mimo-vllm.sh.
good_gpus="GPU-2294a30b-1e9a-ee22-3718-440745001ca6,GPU-2db65627-8c70-7e59-d3e2-05d703005a6a,GPU-f834c78d-53df-9eeb-2c9b-3cd67d773ee1,GPU-82b8a47c-7af1-9411-bc61-63b14adc7444,GPU-ce7958d6-4923-4ab8-b1bb-0b8afd99e96b,GPU-2c1e1a64-434e-fe39-646d-2baaf112db1b,GPU-f4e3f5a7-aed2-ecdd-4a13-97e85984b8cf,GPU-8f3da41a-ad26-a498-2661-e2a108fd2815"

# Models drive layout (user convention): main model at /opt/models/inkling/,
# DFlash draft at /opt/models/inkling/dflash/ — one RO mount covers both.
MODEL_DIR=/opt/models/inkling
JIT_CACHE=/home/tom/.cache/inkling-sglang   # torch/flashinfer JIT cache across restarts

# ---- sm120 A/B levers (see README fallback table) ----
# This sglang branch is sm120-aware: fp4 'auto' explicitly picks flashinfer_cutlass on
# SM120 (help text) — so auto beats copying the B300 recipe's flashinfer_trtllm here.
# The image vendors b12x kernels but SGLang has no native runner enum; the local
# modelopt overlay provides the opt-in integration used by the offline experiments.
# Inkling's rel-attention impl asserts backend in ("fa4","triton") — sglang's generic
# flashinfer auto-pick crashes at first forward (inkling_common/attn.py:610). fa4 was
# TRIED AND REFUTED on sm120 (2026-07-16): "AssertionError: rel_bias (sheared bias) is
# only supported on SM9x/10x". triton is the only Inkling attention path on this box.
ATTN_BACKEND="${ATTN_BACKEND:-triton}"
FP4_GEMM="${FP4_GEMM:-auto}"       # auto -> flashinfer_cutlass on sm120; A/B: flashinfer_trtllm, cutlass, marlin
# Production MoE path: flashinfer_cutlass performs the raw ModelOpt weight prep,
# then the overlay dispatches the corrected native sm120 B12x fused kernel.
# Explicit fallback: SGLANG_ENABLE_B12X_MOE=0 MOE_RUNNER=marlin.
MOE_RUNNER="${MOE_RUNNER:-flashinfer_cutlass}"
B12X_MOE="${SGLANG_ENABLE_B12X_MOE:-1}"
# Inkling's mxfp8 path is FA4 block-scaled and incompatible with the required
# Triton attention backend. Native fp8_e4m3 allocates a much larger pool, but
# corrupts decode output even with calibrated per-rank/per-layer scales on this
# build. Keep BF16/auto as the correctness default.
KV_DTYPE="${KV_DTYPE:-auto}"
# BF16 at 0.91 is the highest serving-safe setting tested: it survives 128K
# eager prefill plus decode after all DFlash graphs. 0.92 boots but OOMs under
# that workload. Experimental fp8_e4m3 can allocate at 0.93 but corrupts output.
if [ -z "${MEM_FRAC:-}" ]; then
  if [ "$KV_DTYPE" = fp8_e4m3 ]; then MEM_FRAC=0.93; else MEM_FRAC=0.91; fi
fi
CONTEXT_LENGTH="${CONTEXT_LENGTH:-1048576}"
SPEC="${SPEC:-dflash}"         # dflash | mtp | off
# Breakable prefill graphs currently replay text embeddings but silently lose/corrupt
# image/audio embedding placement. Keep eager prefill as the correctness default;
# PREFILL_GRAPH=on remains an explicit text-only benchmarking lever.
PREFILL_GRAPH="${PREFILL_GRAPH:-off}" # off | on
SWA_RATIO="${SWA_RATIO:-1.0}"         # hybrid KV balance; 0.10 hard-caps every sequence near 52k tokens
DECODE_GRAPH_MAX=32

attn_args=()
[ -n "$ATTN_BACKEND" ] && attn_args=(--attention-backend "$ATTN_BACKEND")

spec_args=()
case "$SPEC" in
  dflash)
    # trtllm_mha draft attention NOT set (pending upstream per modal-labs card; sm100-only).
    # NOT in this build (modal-labs "pending upstream"): --speculative-draft-kv-cache-dtype
    spec_args=(--speculative-algorithm DFLASH
      --speculative-draft-model-path /model/dflash
      --speculative-dflash-block-size 16
      --speculative-draft-model-quantization fp8
      --speculative-draft-window-size 4096) ;;
  mtp)
    # Built-in MTP layers, EAGLE-style (sglang cookbook flags). Loads ~65GB extra weights.
    spec_args=(--speculative-algorithm EAGLE --speculative-num-steps 8
      --speculative-eagle-topk 1 --speculative-num-draft-tokens 9
      --enable-multi-layer-eagle --speculative-use-rejection-sampling) ;;
  off) spec_args=() ;;
  *) echo "SPEC must be dflash|mtp|off" >&2; exit 1 ;;
esac

prefill_graph_args=(
  --cuda-graph-backend-prefill breakable
  --cuda-graph-max-bs-prefill 4096
  --cuda-graph-bs-prefill 128 256 384 512 768 1024 1536 2048 2560 3072 3584 4096
)
case "$PREFILL_GRAPH" in
  on) ;;
  off) prefill_graph_args=(--disable-prefill-cuda-graph) ;;
  *) echo "PREFILL_GRAPH must be off|on" >&2; exit 1 ;;
esac
b12x_mount_args=()
if [ "$B12X_MOE" = 1 ]; then
  # The mounted dynamic kernel fits RTX sm120 shared memory and the wrapper
  # preallocates its graph-safe workspace. Keep normal decode graphs enabled;
  # prefill graph policy is selected independently above for correctness.
  # DFlash verifies 16 tokens/request. Batch 8 is the first useful
  # concurrency point above B12x's 640-routed-row static cutover; capture it
  # along with bs1..7 while keeping graph memory/startup bounded.
  DECODE_GRAPH_MAX=8
  b12x_mount_args=(
    -v /home/tom/build/inkling-b12x-graft/flashinfer-cute-dsl-vendored:/usr/local/lib/python3.12/dist-packages/flashinfer/fused_moe/cute_dsl:ro
    -v /home/tom/build/inkling-b12x-graft/fp4_common.py:/usr/local/lib/python3.12/dist-packages/flashinfer/cute_dsl/fp4_common.py:ro
  )
fi

# Decode-graph controls are useful for isolating cache/backend failures. FP8's
# bs1 graph faults, so its diagnostic mode captures bs2..8 and pads lone work.
DECODE_GRAPH="${DECODE_GRAPH:-on}" # on | off
DECODE_GRAPH_BS="${DECODE_GRAPH_BS:-}"
if [ -z "$DECODE_GRAPH_BS" ] && [ "$KV_DTYPE" = fp8_e4m3 ] && [ "$DECODE_GRAPH_MAX" = 8 ]; then
  DECODE_GRAPH_BS="2 3 4 5 6 7 8"
fi
decode_graph_args=(--cuda-graph-max-bs-decode "$DECODE_GRAPH_MAX")
case "$DECODE_GRAPH" in
  on)
    if [ -n "$DECODE_GRAPH_BS" ]; then
      read -r -a decode_graph_bs <<< "$DECODE_GRAPH_BS"
      decode_graph_args+=(--cuda-graph-bs-decode "${decode_graph_bs[@]}")
    fi ;;
  off) decode_graph_args=(--cuda-graph-backend-decode disabled) ;;
  *) echo "DECODE_GRAPH must be on|off" >&2; exit 1 ;;
esac

mkdir -p "$JIT_CACHE"
docker rm -f "$name" 2>/dev/null || true

exec docker run ${DETACH:+-d} --name "$name" --network host --ipc host \
  --gpus "\"device=$good_gpus\"" --init \
  --shm-size 32g --ulimit memlock=-1 --ulimit nofile=1048576:1048576 --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES="$good_gpus" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HUB_OFFLINE=1 \
  -e SGLANG_ENABLE_UNIFIED_RADIX_TREE=1 \
  -e SGLANG_ENABLE_B12X_MOE="$B12X_MOE" \
  -e NCCL_IB_DISABLE=1 -e NCCL_P2P_DISABLE=0 -e NCCL_P2P_LEVEL=SYS \
  -e NCCL_SHM_DISABLE=0 -e NCCL_MIN_NCHANNELS=8 -e NCCL_PROTO=LL,LL128,Simple \
  -v "$MODEL_DIR":/model:ro \
  -v "$JIT_CACHE":/root/.cache \
  "${b12x_mount_args[@]}" \
  -v /opt/models/inkling-service/overlays/inkling.py:/sgl-workspace/sglang/python/sglang/srt/models/inkling.py:ro \
  -v /opt/models/inkling-service/overlays/inkling_moe.py:/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/inkling_moe.py:ro \
  -v /opt/models/inkling-service/overlays/helion-configs:/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs:ro \
  -v /opt/models/inkling-service/overlays/inkling_common_moe.py:/sgl-workspace/sglang/python/sglang/srt/models/inkling_common/moe.py:ro \
  -v /opt/models/inkling-service/overlays/logits_processor.py:/sgl-workspace/sglang/python/sglang/srt/layers/logits_processor.py:ro \
  -v /opt/models/inkling-service/overlays/modelopt_quant.py:/sgl-workspace/sglang/python/sglang/srt/layers/quantization/modelopt_quant.py:ro \
  "$image" sglang serve \
    --model-path /model \
    --served-model-name turin \
    --host 0.0.0.0 --port "$port" \
    --tp 8 \
    --context-length "$CONTEXT_LENGTH" \
    --trust-remote-code \
    --quantization modelopt_fp4 \
    --kv-cache-dtype "$KV_DTYPE" \
    "${attn_args[@]}" \
    --fp4-gemm-backend "$FP4_GEMM" \
    --moe-runner-backend "$MOE_RUNNER" \
    --disable-custom-all-reduce \
    --page-size 128 \
    --mamba-radix-cache-strategy extra_buffer \
    --enable-scattered-sconv \
    --enable-multimodal \
    --reasoning-parser inkling --tool-call-parser inkling \
    --mem-fraction-static "$MEM_FRAC" \
    --max-running-requests 32 \
    --swa-full-tokens-ratio "$SWA_RATIO" \
    --mamba-full-memory-ratio 0.10 \
    --chunked-prefill-size 8192 \
    "${decode_graph_args[@]}" \
    "${prefill_graph_args[@]}" \
    --watchdog-timeout 900 \
    --weight-loader-prefetch-checkpoints --weight-loader-prefetch-num-threads 8 \
    "${spec_args[@]}"
