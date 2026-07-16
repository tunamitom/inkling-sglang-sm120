# Inkling on RTX PRO 6000 Blackwell (sm120) — SGLang + DFlash serving kit

Everything needed to serve **[thinkingmachines/Inkling-NVFP4](https://huggingface.co/thinkingmachines/Inkling-NVFP4)** (975B / 41B-active MoE, 1M ctx, image+audio in) with **DFlash speculative decoding** on 8× RTX PRO 6000 Blackwell (sm120) — a target the official recipes don't cover (they stop at B200/B300/H200/MI35x).

Everything here was validated in production on 2026-07-16 (8× RTX PRO 6000 Blackwell Max-Q 96GB, PCIe, dual-NUMA EPYC). The fixes are small and mostly architecture-generic, so they should transfer to the smaller Inkling variants and to other sm120 boxes.

## Results (TP8, DFlash block-16, synthetic bench prompts)

| | C1 ctx0 | C1 8k | C4 agg | C8 agg | C16 agg | prefill 8k |
|---|---|---|---|---|---|---|
| marlin MoE (safe fallback) | 54.7 | 50.9 | 105.7 | — | 99.3* | 4,084 tok/s |
| **B12x MoE (this kit)** | **54.6** | 50.5 | **138.3** | **244.8** | **329.4** | **5,446–6,041 tok/s** |

\* marlin C16 hit a warmup timeout. DFlash accept length is content-dependent: ~5.1 on math/reasoning, ~2.2 on chat (bench prompts ~1.75), so real-content decode runs faster than the table.

## What's in the box

```
overlays/                 # 5 SGLang source files + helion AOT configs, RO-mounted over the image
flashinfer-b12x-sm120/    # corrected FlashInfer cute_dsl tree (B12x sm120 NVFP4 MoE kernels)
docker-compose.yaml       # runs the whole thing (alias "inkling", port 8001)
harness/                  # standalone kernel launch/numerics harnesses (run on one spare GPU)
turin/                    # the exact production launcher + systemd unit from our box, for reference
```

Serving image: **`ghcr.io/tunamitom/inkling-sglang:cu13-20260716-ffmpeg`** — the official `lmsysorg/sglang:inkling-cu13` day-0 image (SGLang PR [#31358](https://github.com/sgl-project/sglang/pull/31358)) pinned + FFmpeg 6 added for TorchCodec audio input. All fixes are overlay mounts on top of it; nothing else is rebuilt.

## Quickstart

```bash
# 1. weights (~552 GiB + 6.5 GiB draft)
hf download thinkingmachines/Inkling-NVFP4 --local-dir ./models/inkling
hf download modal-labs/Inkling-NVFP4-DFlash --local-dir ./models/inkling/dflash

# 2. serve (8 GPUs, port 8001, model name "inkling")
docker compose up -d

# 3. use it
curl localhost:8001/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling","messages":[{"role":"user","content":"What is 17*23?"}]}'
```

## The sm120 fixes (why stock doesn't work)

**SGLang overlays** (`overlays/`, mounted read-only over the image's sources):

1. `inkling.py` — **DFlash aux-hidden capture was missing entirely** on `InklingForConditionalGeneration` (the worker refuses to start). Ported the qwen3/gemma4 capture pattern; the Inkling wrinkle is that the layer-boundary hidden state only materializes as `attn_norm`'s residual output inside the *next* layer (deferred `mlp_sconv`), so capture happens at layer level after `_attn_block`/`_breakable_attn_group`, cloned before in-place norm updates. Also adds the `lm_head` delegation the DFlash draft borrows.
2. `logits_processor.py` — an Inkling-PR override ("always prefer `hidden_states_before_norm`", added for MTP) **silently replaced the [N, 6·H] DFlash feature concat with the plain [N, H] hidden**. Skipped when aux capture is active. This was the nastiest bug of the bring-up.
3. `inkling_common_moe.py` — `emit_packed_topk` assumed the sm100-only `trtllm_routed` runner; sm120 fallback runners need standard topk (crash otherwise).
4. `inkling_moe.py` — the bf16 grouped-GEMM Triton configs want 110–147KB of shared memory; sm120 has ~99KB. `num_stages=2` on cc≥12.
5. `helion-configs/` — the image ships no `*_sm_120.json` Helion AOT-autotune configs; seeded all 5 kernel families from sm_100 (works; a proper `HELION_AOT_AUTOTUNE=create` retune is a further polish).
6. `modelopt_quant.py` — routes the NVFP4 fused-MoE apply to the **B12x sm120 kernels** below (keeping FlashInfer-cutlass weight prep), because the stock `flashinfer_cutlass` sm120 fused-MoE kernel produces **numerically wrong output** for Inkling. Kill switch: `SGLANG_ENABLE_B12X_MOE=0` + `MOE_RUNNER=marlin`.

**FlashInfer B12x kernel corrections** (`flashinfer-b12x-sm120/`, replaces `flashinfer/fused_moe/cute_dsl` and `flashinfer/cute_dsl/fp4_common.py`; validated against a dequantized reference on real Inkling weights — rel 0.053, cosine 0.9986):

- ModelOpt W13 half-order is `[gate, up]`; the vendored kernels assumed `[up, gate]`.
- Fixed the FC1 activation-scale contract (`fc*_input_scale = 1/input_scale_quant`, `w*_alpha = g*_alphas` — the input scale is independent of the post-GEMM alpha).
- Precise FP4 quantizer now passes the inverse physical step to `quantize_and_pack_16`.
- The gated dynamic MoE pipeline is capped at 2 stages so it fits sm120's 101,376-byte shared-memory limit (it was asking for 118,784 and failing to launch).
- Graph-safe pre-allocated 8192-token dynamic workspace; DFlash decode graphs captured to batch 8 (static kernels for bs1–6, dynamic for 7–8, eager-dynamic above).

**Config verdicts** (see `docker-compose.yaml` / `turin/start-inkling-sglang.sh`):

- `--attention-backend triton` — the only working Inkling attention on sm120 (`fa4`'s rel-bias kernel asserts SM9x/10x-only; the generic `flashinfer` backend is rejected by the model).
- **Prefill CUDA graphs OFF** (eager prefill): SGLang's breakable prefill-graph replay silently corrupts image/audio embedding placement (text is fine — enable `PREFILL_GRAPH=on` only for text-only benchmarking). Decode/DFlash graphs stay on.
- bf16 KV (`auto`): this is the verified production setting. At `MEM_FRAC=0.91`, the balanced resident pools hold **237,696 tokens per component** while the advertised model context remains 1,048,576 tokens; requests beyond resident capacity are retracted rather than silently changing the context limit. This setting leaves about 2.95 GiB/GPU after all target+DFlash graphs and passed 128K eager prefill plus 8K sustained decode. `0.92` allocates 253,568 tokens and boots, but OOMs under that same serving stress, so it is not the default.
- `--swa-full-tokens-ratio 1.0` — found while benchmarking: the recipe's `0.10` unbalances SGLang's hybrid KV pools (521k-token full pool but only a 52k SWA pool), which **hard-caps every sequence near 52k tokens** while most full-attention capacity sits idle. `1.0` balances both pools at 237,696 tokens with the validated 0.91 memory fraction.
- PCIe boxes: `--disable-custom-all-reduce` + NCCL P2P (no symm-mem).

### FP8 KV-cache investigation

Native Triton `fp8_e4m3` KV was tested because it raises the balanced resident pool from **237,696 to 553,088 tokens** (2.33×) at `MEM_FRAC=0.93`. It is **not correct for Inkling on this build**:

- The checkpoint explicitly declares `kv_cache_quant_algo: none`; it contains no KV calibration. SGLang's fallback scale `1.0` clips late-layer values (BF16 instrumentation observed V absolute maxima up to 1,712 versus E4M3's finite maximum of 448).
- We calibrated all 66 layers independently on all 8 TP ranks from a BF16 forward pass, using E4M3 scales from `max(abs(K), abs(V)) / 400` (observed scale range 0.0284375–4.28). All 528 scales loaded and the 553,088-token service started normally.
- Generation still collapsed into repeated `!` tokens. The result was identical with decode CUDA graphs enabled and disabled, so it is not graph replay. Widening cached K/V attention dot products back to BF16 also did not restore correctness.
- `mxfp8` is a separate FA4 block-scaled path and cannot run with Inkling's required Triton relative-attention backend (`q_descale` is unsupported).

Verdict: keep `KV_DTYPE=auto` for serving. `KV_DTYPE=fp8_e4m3` remains only a launcher diagnostic; it automatically uses the tested 0.93 memory fraction and excludes the crashing bs1 decode graph. `DECODE_GRAPH=off` selects eager decode, and `CONTEXT_LENGTH` controls the advertised limit.

**Do not retry**: stock `flashinfer_cutlass` MoE execution (wrong numerics), `flashinfer_cutedsl` (sm100-only wrapper), forcing B12x static past 640 routed rows, `fa4` attention, or FP8 KV for production output on this image.

## Harnesses

`harness/` has the standalone scripts used to isolate everything on one spare GPU without touching a serving box: kernel-launch sweep across the static/dynamic backends (`b12x_moe_harness.py`), numerics vs a dequantized ModelOpt reference on real weights (`b12x_moe_numerics_v2.py`, `b12x_moe_exact_numerics.py`), and a bare fp4-GEMM smoke test (`sm120_kernel_smoke.py`).

## Credits & licenses

Apache-2.0 (see LICENSE). The overlays are modified files from [sgl-project/sglang](https://github.com/sgl-project/sglang) (Apache-2.0); `flashinfer-b12x-sm120/` is a corrected copy of the [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) vendored cute_dsl tree (Apache-2.0), whose sm12x MoE kernels originate from [lukealonso/b12x](https://github.com/lukealonso/b12x). Model by [Thinking Machines](https://huggingface.co/thinkingmachines); DFlash draft by [modal-labs](https://huggingface.co/modal-labs/Inkling-NVFP4-DFlash); DFlash algorithm by [z-lab](https://github.com/z-lab/dflash).
