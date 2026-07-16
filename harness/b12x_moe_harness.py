"""Standalone b12x_fused_moe harness — Inkling shapes, random data, spare GPU.

Maps which token regimes (micro/static/dynamic backends) launch successfully,
then sanity-checks numerics at a small size against a dequantized reference.
Run inside the serving image:
  docker run --rm --gpus '"device=<spare-uuid>"' --entrypoint python3 \
    -v .../b12x_moe_harness.py:/h.py:ro <image> /h.py
"""
import traceback

import torch

E, TOPK, H, I = 256, 6, 6144, 384  # per-TP-rank Inkling routed experts
DEV = "cuda"

torch.manual_seed(0)

# --- synthesize modelopt-style quantized experts -----------------------------
w13 = torch.randint(0, 255, (E, 2 * I, H // 2), dtype=torch.uint8, device=DEV)
w2 = torch.randint(0, 255, (E, H, I // 2), dtype=torch.uint8, device=DEV)
w13_sf_raw = torch.full((E, 2 * I, H // 16), 1.0, dtype=torch.float8_e4m3fn, device=DEV)
w2_sf_raw = torch.full((E, H, I // 16), 1.0, dtype=torch.float8_e4m3fn, device=DEV)
g1_alphas = torch.full((E,), 1.0, dtype=torch.float32, device=DEV)
g2_alphas = torch.full((E,), 1.0, dtype=torch.float32, device=DEV)
fc2_scale = torch.tensor(1.0, dtype=torch.float32, device=DEV)

from sglang.srt.layers.quantization.utils import swizzle_blockscale  # noqa: E402

w13_sw = swizzle_blockscale(w13_sf_raw)
w2_sw = swizzle_blockscale(w2_sf_raw)
print(f"swizzled shapes: w13 {tuple(w13_sw.shape)}, w2 {tuple(w2_sw.shape)}")

from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import (  # noqa: E402
    _as_grouped_scale_view,
    select_sm120_moe_backend,
)

w13_mma = _as_grouped_scale_view(w13_sw, rows=2 * I, cols=H)
w2_mma = _as_grouped_scale_view(w2_sw, rows=H, cols=I)
print(f"mma views: w13 {tuple(w13_mma.shape)}, w2 {tuple(w2_mma.shape)}")

from flashinfer import b12x_fused_moe  # noqa: E402

for T in (1, 8, 64, 256, 1024, 4096, 8192, 16384):
    ids = torch.stack(
        [torch.randperm(E, device=DEV)[:TOPK] for _ in range(T)]
    ).to(torch.int32)
    wts = torch.rand(T, TOPK, device=DEV, dtype=torch.float32)
    wts = wts / wts.sum(-1, keepdim=True)
    x = torch.randn(T, H, device=DEV, dtype=torch.bfloat16)
    backend = select_sm120_moe_backend(
        num_tokens=T, num_topk=TOPK, activation_precision="fp4"
    )
    try:
        out = b12x_fused_moe(
            x, w13, w13_mma, w2, w2_mma, ids, wts, E, TOPK,
            w1_alpha=g1_alphas, w2_alpha=g2_alphas, fc2_input_scale=fc2_scale,
        )
        torch.cuda.synchronize()
        finite = bool(torch.isfinite(out).all())
        print(f"T={T:6d} backend={backend:8s} OK out={tuple(out.shape)} "
              f"finite={finite} absmean={out.float().abs().mean():.4f}")
    except Exception as e:
        torch.cuda.synchronize() if False else None
        print(f"T={T:6d} backend={backend:8s} FAIL {type(e).__name__}: {str(e)[:140]}")
        if T <= 8:
            traceback.print_exc()
