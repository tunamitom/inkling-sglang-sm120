"""sm120 live smoke: does the b12x-derived fp4 GEMM path in flashinfer run on our RTX PRO 6000?
Runs ONLY on whatever GPU CUDA sees (launched pinned to the spare). Defensive: introspects
signatures, tries standard call patterns, reports rather than crashes.
"""
import inspect, time, traceback
import torch
import flashinfer

dev = torch.cuda.get_device_properties(0)
print(f"GPU: {dev.name}  cc={dev.major}.{dev.minor}  vram={dev.total_memory/2**30:.0f}GB")

print("\n-- fp4_quantize signature:")
print("  ", inspect.signature(flashinfer.fp4_quantize))
print("-- mm_fp4 signature:")
print("  ", inspect.signature(flashinfer.mm_fp4))

M, K, N = 128, 6144, 3072  # Inkling routed-expert-ish shapes
a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)

try:
    a_gs = (448 * 6) / a.float().abs().amax()
    b_gs = (448 * 6) / b.float().abs().amax()
    aq, a_sf = flashinfer.fp4_quantize(a, a_gs)
    bq, b_sf = flashinfer.fp4_quantize(b, b_gs)
    print(f"quantize OK: aq {tuple(aq.shape)} {aq.dtype}, sf {tuple(a_sf.shape)} {a_sf.dtype}")
except Exception:
    print("fp4_quantize FAILED:"); traceback.print_exc(); raise SystemExit(1)

out = None
alpha = 1.0 / (a_gs * b_gs)
attempts = [
    ("mm_fp4(aq, bq.T, a_sf, b_sf.T, alpha, bf16)",
     lambda: flashinfer.mm_fp4(aq, bq.t(), a_sf, b_sf.t(), alpha, torch.bfloat16)),
    ("mm_fp4(aq, bq.T, a_sf, b_sf.T, alpha, bf16, backend='cutlass')",
     lambda: flashinfer.mm_fp4(aq, bq.t(), a_sf, b_sf.t(), alpha, torch.bfloat16, backend="cutlass")),
]
for label, fn in attempts:
    try:
        t0 = time.time()
        out = fn(); torch.cuda.synchronize()
        print(f"CALL OK ({label}) first-call {time.time()-t0:.1f}s (incl. JIT), out {tuple(out.shape)} {out.dtype}")
        break
    except Exception as e:
        print(f"attempt failed ({label}): {type(e).__name__}: {str(e)[:200]}")

if out is not None:
    ref = (a.float() @ b.float().t())
    rel = (out.float() - ref).abs().mean() / ref.abs().mean()
    n = 20; torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    print(f"mean rel err vs bf16 ref: {rel:.4f} (fp4 => ~0.03-0.1 expected)")
    print(f"steady-state: {dt*1e6:.0f} us/call  ({2*M*K*N/dt/1e12:.1f} TFLOP/s)")
    print("VERDICT: sm120 fp4 GEMM path WORKS in this image")
else:
    print("VERDICT: public mm_fp4 patterns failed — check serve-time logs instead")

print("\n-- b12x_fused_moe presence:")
try:
    from flashinfer import b12x_fused_moe, B12xMoEWrapper  # noqa: F401
    print("importable; capability gate [120,121]; source_format default:",
          inspect.signature(b12x_fused_moe).parameters["source_format"].default)
except Exception as e:
    print("import failed:", e)
