"""Validate patched B12x scale plumbing with real Inkling NVFP4 experts."""

import json
import os
import struct

import torch

MODEL = "/model"
LAYER = int(os.environ.get("LAYER", "10"))
E_SUB = 16
TOPK = 6
TOKENS = int(os.environ.get("TOKENS", "16"))
FAST_MATH = os.environ.get("FAST_MATH", "1") == "1"
DEVICE = "cuda"
BLOCK = 16

torch.manual_seed(11)
weight_map = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]


def _dtype(name):
    return {
        "U8": torch.uint8,
        "F8_E4M3": torch.float8_e4m3fn,
        "F32": torch.float32,
        "BF16": torch.bfloat16,
    }[name]


def load_tensor(name, experts=None):
    with open(os.path.join(MODEL, weight_map[name]), "rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
        info = header[name]
        shape = info["shape"]
        dtype = _dtype(info["dtype"])
        elem_size = torch.empty((), dtype=dtype).element_size()
        count = 1
        target_shape = shape
        if experts is not None:
            target_shape = [experts, *shape[1:]]
        for dim in target_shape:
            count *= dim
        handle.seek(8 + header_len + info["data_offsets"][0])
        raw = handle.read(count * elem_size)
    return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(target_shape)


prefix = f"model.llm.layers.{LAYER}.mlp.experts"
w13 = load_tensor(f"{prefix}.w13_weight", E_SUB).to(DEVICE)
w13_sf = load_tensor(f"{prefix}.w13_weight.scale", E_SUB).to(DEVICE)
w13_scale2 = load_tensor(f"{prefix}.w13_weight.scale2", E_SUB).float().to(DEVICE).reshape(E_SUB)
w2 = load_tensor(f"{prefix}.w2_weight", E_SUB).to(DEVICE)
w2_sf = load_tensor(f"{prefix}.w2_weight.scale", E_SUB).to(DEVICE)
w2_scale2 = load_tensor(f"{prefix}.w2_weight.scale2", E_SUB).float().to(DEVICE).reshape(E_SUB)
w13_amax = load_tensor(f"{prefix}.w13_weight.input_amax").float().max().to(DEVICE)
w2_amax = load_tensor(f"{prefix}.w2_weight.input_amax").float().max().to(DEVICE)

intermediate2, packed_hidden = w13.shape[1:]
hidden = packed_hidden * 2
intermediate = intermediate2 // 2

# SGLang's ModelOpt loader contract:
#   input_scale_quant = 1 / raw_input_scale = 448*6/input_amax
#   g_alpha = raw_input_scale * weight_scale2 = weight_scale2/input_scale_quant
a1_gscale = 448.0 * 6.0 / w13_amax
a2_gscale = 448.0 * 6.0 / w2_amax
a1_input_scale = 1.0 / a1_gscale
a2_input_scale = 1.0 / a2_gscale
w1_alpha = w13_scale2 / a1_gscale
w2_alpha = w2_scale2 / a2_gscale

from sglang.srt.layers.quantization.utils import swizzle_blockscale
from flashinfer import B12xMoEWrapper, b12x_fused_moe
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import (
    _as_grouped_scale_view,
)

w13_mma = _as_grouped_scale_view(
    swizzle_blockscale(w13_sf), rows=intermediate2, cols=hidden
)
w2_mma = _as_grouped_scale_view(
    swizzle_blockscale(w2_sf), rows=hidden, cols=intermediate
)

ids = torch.stack(
    [torch.randperm(E_SUB, device=DEVICE)[:TOPK] for _ in range(TOKENS)]
).to(torch.int32)
weights = torch.rand(TOKENS, TOPK, device=DEVICE)
weights /= weights.sum(-1, keepdim=True)
x = torch.randn(TOKENS, hidden, device=DEVICE, dtype=torch.bfloat16) * 0.5

out = b12x_fused_moe(
    x,
    w13,
    w13_mma,
    w2,
    w2_mma,
    ids,
    weights,
    E_SUB,
    TOPK,
    w1_alpha=w1_alpha,
    w2_alpha=w2_alpha,
    fc1_input_scale=a1_input_scale,
    fc2_input_scale=a2_input_scale,
    fast_math=FAST_MATH,
)
torch.cuda.synchronize()

fp4 = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    device=DEVICE,
)
fp4_positive = fp4[:8]


def dequant_fp4(packed, rows, cols):
    low = (packed & 0xF).long()
    high = ((packed >> 4) & 0xF).long()
    return torch.stack((fp4[low], fp4[high]), dim=-1).reshape(rows, cols)


def apply_scales(raw, scales, rows, cols):
    blocks = cols // BLOCK
    expanded = scales.float()[:rows, :blocks].unsqueeze(-1).expand(rows, blocks, BLOCK)
    return raw * expanded.reshape(rows, cols)


def quantize_dequant_contract(values, global_scale):
    blocked = values.reshape(-1, BLOCK)
    block_max = blocked.abs().amax(-1)
    sf = (block_max * global_scale / 6.0).clamp(max=448.0)
    sf = sf.to(torch.float8_e4m3fn).float()
    physical_step = sf.unsqueeze(-1).expand_as(blocked).reshape(-1) / global_scale
    scaled = values / physical_step.clamp(min=1e-30)
    index = (scaled.abs().clamp(max=6).unsqueeze(-1) - fp4_positive).abs().argmin(-1)
    quantized = scaled.sign() * fp4_positive[index]
    # B12x's accumulator-domain contract deliberately retains global_scale;
    # the combined ModelOpt alpha contains its reciprocal.
    return quantized * sf.unsqueeze(-1).expand_as(blocked).reshape(-1)


reference = torch.zeros(TOKENS, hidden, device=DEVICE)
for token in range(TOKENS):
    xq = quantize_dequant_contract(x[token].float(), float(a1_gscale))
    for route in range(TOPK):
        expert = int(ids[token, route])
        gate = apply_scales(
            dequant_fp4(w13[expert, :intermediate], intermediate, hidden),
            w13_sf[expert, :intermediate],
            intermediate,
            hidden,
        )
        up = apply_scales(
            dequant_fp4(w13[expert, intermediate:], intermediate, hidden),
            w13_sf[expert, intermediate:],
            intermediate,
            hidden,
        )
        gate_out = (gate @ xq) * w1_alpha[expert]
        up_out = (up @ xq) * w1_alpha[expert]
        activated = (torch.sigmoid(gate_out) * gate_out * up_out).bfloat16().float()
        iq = quantize_dequant_contract(activated, float(a2_gscale))
        down = apply_scales(
            dequant_fp4(w2[expert], hidden, intermediate),
            w2_sf[expert],
            hidden,
            intermediate,
        )
        reference[token] += weights[token, route] * ((down @ iq) * w2_alpha[expert])


def metrics(candidate, target):
    relative = ((candidate.float() - target).norm() / target.norm()).item()
    cosine = torch.nn.functional.cosine_similarity(
        candidate.float().flatten(), target.flatten(), dim=0
    ).item()
    return relative, cosine


relative, cosine = metrics(out, reference)
print(
    f"layer={LAYER} hidden={hidden} intermediate={intermediate} "
    f"tokens={TOKENS} fast_math={FAST_MATH}"
)
print(
    f"a1_input_scale={a1_input_scale.item():.7g} "
    f"a2_input_scale={a2_input_scale.item():.7g}"
)
print(f"kernel_absmean={out.float().abs().mean():.6f} reference_absmean={reference.abs().mean():.6f}")
print(f"relative_error={relative:.6f} cosine={cosine:.7f}")

# Also prove the wrapper path threads the new scale independently.
wrapper = B12xMoEWrapper(
    num_experts=E_SUB,
    top_k=TOPK,
    hidden_size=hidden,
    intermediate_size=intermediate,
    use_cuda_graph=False,
    quant_mode="nvfp4",
)
wrapped = wrapper.run(
    x=x,
    w1_weight=w13,
    w1_weight_sf=w13_mma,
    w2_weight=w2,
    w2_weight_sf=w2_mma,
    token_selected_experts=ids,
    token_final_scales=weights,
    w1_alpha=w1_alpha,
    w2_alpha=w2_alpha,
    fc1_input_scale=a1_input_scale,
    fc2_input_scale=a2_input_scale,
    fast_math=FAST_MATH,
)
torch.cuda.synchronize()
wrapper_relative, wrapper_cosine = metrics(wrapped, reference)
print(f"wrapper_relative_error={wrapper_relative:.6f} wrapper_cosine={wrapper_cosine:.7f}")

if relative >= 0.08 or cosine <= 0.997 or wrapper_relative >= 0.08:
    raise SystemExit("NUMERICS_MISMATCH")
print("NUMERICS_OK")
