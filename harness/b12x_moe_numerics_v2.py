"""b12x MoE numerics vs the canonical b12x test reference — REAL Inkling weights.

Loads the first E_SUB experts of one layer from /opt/models/inkling (mounted at
/model in the container), swizzles blockscales exactly like serving does, runs
b12x_fused_moe, and compares against the reference math copied from
b12x/tests/test_tp_moe_reference.py::_moe_reference_nvfp4 (gs=1, alpha=scale2 —
Inkling ships no activation input scales).
"""
import json
import os
import struct

import torch

MODEL = "/model"
LAYER = 10
E_SUB, TOPK, T = 16, 6, 16
DEV = "cuda"
torch.manual_seed(11)

idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))
wm = idx["weight_map"]

def load_partial(name, num_experts):
    shard = os.path.join(MODEL, wm[name])
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        info = hdr[name]
        shape = info["shape"]
        dt = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn,
              "F32": torch.float32, "BF16": torch.bfloat16}[info["dtype"]]
        elem = {"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}[info["dtype"]]
        per_expert = 1
        for s in shape[1:]:
            per_expert *= s
        f.seek(base + info["data_offsets"][0])
        raw = f.read(num_experts * per_expert * elem)
    t = torch.frombuffer(bytearray(raw), dtype=dt).reshape(num_experts, *shape[1:])
    return t, shape

def load_full(name):
    shard = os.path.join(MODEL, wm[name])
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        info = hdr[name]
        dt = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn,
              "F32": torch.float32, "BF16": torch.bfloat16}[info["dtype"]]
        f.seek(base + info["data_offsets"][0])
        raw = f.read(info["data_offsets"][1] - info["data_offsets"][0])
    return torch.frombuffer(bytearray(raw), dtype=dt).reshape(info["shape"])

P = f"model.llm.layers.{LAYER}.mlp.experts"
w13, w13_shape = load_partial(f"{P}.w13_weight", E_SUB)
w13_sf, _ = load_partial(f"{P}.w13_weight.scale", E_SUB)
w13_gs2, _ = load_partial(f"{P}.w13_weight.scale2", E_SUB)
w2, w2_shape = load_partial(f"{P}.w2_weight", E_SUB)
w2_sf, _ = load_partial(f"{P}.w2_weight.scale", E_SUB)
w2_gs2, _ = load_partial(f"{P}.w2_weight.scale2", E_SUB)
w13_amax = load_full(f"{P}.w13_weight.input_amax").float().max()
w2_amax = load_full(f"{P}.w2_weight.input_amax").float().max()
print(f"w13 {tuple(w13.shape)} sf {tuple(w13_sf.shape)} gs2 {tuple(w13_gs2.shape)}")
print(f"w2  {tuple(w2.shape)} sf {tuple(w2_sf.shape)} gs2 {tuple(w2_gs2.shape)}")

w13, w13_sf = w13.to(DEV), w13_sf.to(DEV)
w2, w2_sf = w2.to(DEV), w2_sf.to(DEV)
I2, Khalf = w13.shape[1], w13.shape[2]
K = Khalf * 2
I = I2 // 2
print(f"K(H)={K} I={I}")

a1_input_scale = (w13_amax / (448.0 * 6.0)).to(DEV)
a2_input_scale = (w2_amax / (448.0 * 6.0)).to(DEV)
a1_gscale = 1.0 / a1_input_scale
a2_gscale = 1.0 / a2_input_scale
weight_g1 = w13_gs2.to(DEV).float().reshape(E_SUB)
weight_g2 = w2_gs2.to(DEV).float().reshape(E_SUB)
g1 = a1_input_scale * weight_g1
g2 = a2_input_scale * weight_g2
fc2_scale = a2_gscale
print("input amax", w13_amax.item(), w2_amax.item())
print("input scale", a1_input_scale.item(), a2_input_scale.item())
print("input reciprocal gscale", a1_gscale.item(), a2_gscale.item())
print(
    "g1 scale2 min/max/mean",
    g1.min().item(),
    g1.max().item(),
    g1.mean().item(),
)
print(
    "g2 scale2 min/max/mean",
    g2.min().item(),
    g2.max().item(),
    g2.mean().item(),
)

from sglang.srt.layers.quantization.utils import swizzle_blockscale  # noqa: E402
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import (  # noqa: E402
    _as_grouped_scale_view,
)
from flashinfer import b12x_fused_moe  # noqa: E402

w13_sw = swizzle_blockscale(w13_sf)
w2_sw = swizzle_blockscale(w2_sf)
w13_mma = _as_grouped_scale_view(w13_sw, rows=I2, cols=K)
w2_mma = _as_grouped_scale_view(w2_sw, rows=K, cols=I)

ids = torch.stack([torch.randperm(E_SUB, device=DEV)[:TOPK] for _ in range(T)]).to(torch.int32)
wts = torch.rand(T, TOPK, device=DEV, dtype=torch.float32)
wts = wts / wts.sum(-1, keepdim=True)
x = (torch.randn(T, K, device=DEV, dtype=torch.bfloat16) * 0.5)

out = b12x_fused_moe(
    x, w13, w13_mma, w2, w2_mma, ids, wts, E_SUB, TOPK,
    w1_alpha=g1, w2_alpha=g2, fc2_input_scale=fc2_scale,
)
torch.cuda.synchronize()

# The vendored API reuses w1_alpha as FC1's activation input gscale.  Pass the
# correct reciprocal activation scale there, and fold the ratio between the
# required post-GEMM alpha and that gscale into FC1's block scales.
w13_sf_folded = (w13_sf.float() * weight_g1[:, None, None]).to(torch.float8_e4m3fn)
w13_mma_folded = _as_grouped_scale_view(
    swizzle_blockscale(w13_sf_folded), rows=I2, cols=K
)
unit_alphas = torch.ones(E_SUB, dtype=torch.float32, device=DEV)
out_folded = b12x_fused_moe(
    x,
    w13,
    w13_mma_folded,
    w2,
    w2_mma,
    ids,
    wts,
    E_SUB,
    TOPK,
    w1_alpha=unit_alphas,
    w2_alpha=g2,
    fc2_input_scale=a2_input_scale,
)
torch.cuda.synchronize()

gauge_outs = {}
for gauge in (0.6, 0.8, 1.2, 1.5, 2.5, 4.0):
    sf_gauge = (
        w13_sf.float() * (weight_g1 / (gauge * gauge))[:, None, None]
    ).to(torch.float8_e4m3fn)
    mma_gauge = _as_grouped_scale_view(
        swizzle_blockscale(sf_gauge), rows=I2, cols=K
    )
    alpha_gauge = torch.full(
        (E_SUB,), gauge, dtype=torch.float32, device=DEV
    )
    gauge_outs[gauge] = b12x_fused_moe(
        x,
        w13,
        mma_gauge,
        w2,
        w2_mma,
        ids,
        wts,
        E_SUB,
        TOPK,
        w1_alpha=alpha_gauge,
        w2_alpha=g2,
        fc2_input_scale=a2_input_scale,
    ).clone()
torch.cuda.synchronize()

# Exercise the serving path's reusable-buffer chunking contract.  Cloning each
# slice must reproduce the one-shot static result exactly.
from flashinfer import B12xMoEWrapper

chunk_wrapper = B12xMoEWrapper(
    num_experts=E_SUB,
    top_k=TOPK,
    hidden_size=K,
    intermediate_size=I,
    use_cuda_graph=True,
    max_num_tokens=T // 2,
    quant_mode="nvfp4",
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import _get_weight_views

chunked_parts = []
for start in range(0, T, T // 2):
    chunked_parts.append(
        chunk_wrapper.run(
            x=x[start : start + T // 2],
            w1_weight=w13,
            w1_weight_sf=w13_mma_folded,
            w2_weight=w2,
            w2_weight_sf=w2_mma,
            token_selected_experts=ids[start : start + T // 2],
            token_final_scales=wts[start : start + T // 2],
            w1_alpha=unit_alphas,
            w2_alpha=g2,
            fc2_input_scale=a2_input_scale,
        ).clone()
    )
out_chunked = torch.cat(chunked_parts, dim=0)
torch.cuda.synchronize()

# ---- reference (verbatim math from b12x test, gs=1) --------------------------
BS = 16
FP4 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                    -0., -.5, -1., -1.5, -2., -3., -4., -6.], device=DEV)
FP4_POS = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=DEV)

def dequant_fp4(p, rows, cols):
    lo = (p & 0xF).to(torch.long); hi = ((p >> 4) & 0xF).to(torch.long)
    return torch.stack([FP4[lo], FP4[hi]], dim=-1).reshape(rows, cols)

def apply_sf(raw, sf, rows, cols):
    nb = cols // BS
    s = sf.float()[:rows, :nb]
    return raw * s.unsqueeze(-1).expand(rows, nb, BS).reshape(rows, cols)

def q_vec(v, gs=1.0):
    cols = v.shape[0]; nb = cols // BS
    b = v.reshape(nb, BS)
    bm = b.abs().amax(-1)
    raw = (bm * gs / 6.0).clamp(max=448.0)
    sf = raw.to(torch.float8_e4m3fn).float()
    stg = sf.unsqueeze(-1).expand(nb, BS).reshape(cols) / gs
    scaled = (v / stg.clamp(min=1e-30))
    # round to nearest fp4 grid value
    sign = scaled.sign()
    mag = scaled.abs().clamp(max=6.0)
    d = (mag.unsqueeze(-1) - FP4_POS).abs()
    qi = d.argmin(-1)
    quant = sign * FP4_POS[qi]
    return quant * sf.unsqueeze(-1).expand(nb, BS).reshape(cols)

ref = torch.zeros(T, K, device=DEV)
for t in range(T):
    xf = x[t].float()
    xq = q_vec(xf, float(a1_gscale))
    for j in range(TOPK):
        e = int(ids[t, j])
        w13sf_e = w13_sf[e]
        up = apply_sf(dequant_fp4(w13[e, :I], I, K), w13sf_e[:I], I, K)
        gate = apply_sf(dequant_fp4(w13[e, I:], I, K), w13sf_e[I:], I, K)
        gate_out = (gate @ xq) * float(g1[e])
        up_out = (up @ xq) * float(g1[e])
        inter = (torch.sigmoid(gate_out) * gate_out * up_out).to(torch.bfloat16).float()
        iq = q_vec(inter, float(a2_gscale))
        down = apply_sf(dequant_fp4(w2[e], K, I), w2_sf[e].float(), K, I)
        ref[t] += float(wts[t, j]) * ((down @ iq) * float(g2[e]))
rel = ((out.float() - ref).norm() / ref.norm()).item()
cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
print(f"out absmean {out.float().abs().mean():.5f}  ref absmean {ref.abs().mean():.5f}")
print(f"rel err {rel:.4f}  cosine {cos:.5f}")
print("VERDICT:", "NUMERICS OK" if rel < 0.15 else "MISMATCH")
rel_folded = ((out_folded.float() - ref).norm() / ref.norm()).item()
cos_folded = torch.nn.functional.cosine_similarity(
    out_folded.float().flatten(), ref.flatten(), dim=0
).item()
print(
    f"folded absmean {out_folded.float().abs().mean():.5f}  "
    f"rel err {rel_folded:.4f}  cosine {cos_folded:.5f}"
)
print("FOLDED VERDICT:", "NUMERICS OK" if rel_folded < 0.15 else "MISMATCH")
for gauge, gauge_out in gauge_outs.items():
    gauge_rel = ((gauge_out.float() - ref).norm() / ref.norm()).item()
    gauge_cos = torch.nn.functional.cosine_similarity(
        gauge_out.float().flatten(), ref.flatten(), dim=0
    ).item()
    print(
        f"gauge {gauge:.2f}: absmean {gauge_out.float().abs().mean():.5f} "
        f"rel err {gauge_rel:.4f} cosine {gauge_cos:.5f}"
    )
chunk_rel = (
    (out_chunked.float() - out_folded.float()).norm() / out_folded.float().norm()
).item()
chunk_ref_rel = ((out_chunked.float() - ref).norm() / ref.norm()).item()
print(f"chunked-vs-one-shot rel err {chunk_rel:.6f}")
print(f"chunked-vs-reference rel err {chunk_ref_rel:.6f}")
print("CHUNK VERDICT:", "NUMERICS OK" if chunk_ref_rel < 0.15 else "MISMATCH")
