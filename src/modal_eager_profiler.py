"""E4 control: is HF-eager SSM/hybrid decode slow because the GPU sits idle between kernels?

Phase 1 attributed the ~2x eager decode gap of Falcon3-Mamba-7B / Falcon-H1-7B to
host-side kernel-launch overhead, by contrast with vLLM's CUDA graphs (different
torch/CUDA stack). This measures it directly on the exact Phase 1 HF stack
(same image as src/modal_benchmark.py: torch 2.5.1+cu124, transformers 4.57.x,
mamba_ssm / causal_conv1d / flash_attn fused kernels), at B=1 and 2K context:

  * unprofiled decode wall time per token (CUDA events, same recipe as Phase 1);
  * a torch.profiler trace of the same generate() call, from which we take, over
    the decode steps only: GPU busy time (union of kernel intervals), kernels per
    token, and cudaLaunchKernel calls per token.

If busy time per token is close to vLLM's B=1 TPOT while wall time is ~2x it,
the gap is GPU idle time between kernels (launch / dispatch overhead), not
memory bandwidth. The profiler adds CPU overhead, so wall-time figures come
from the unprofiled run; the trace contributes busy time and kernel counts.

Usage: modal run src/modal_eager_profiler.py
"""
import json
import os
import statistics
from pathlib import Path
from typing import Any

import modal

APP_NAME = "tii-falcon-eager-profiler"
CACHE_DIR = "/cache"
HF_CACHE_DIR = f"{CACHE_DIR}/hf"
volume = modal.Volume.from_name("tii-falcon-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

# Identical to src/modal_benchmark.py (Phase 1 HF eager stack).
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "ninja-build", "clang")
    .pip_install("torch==2.5.1", "packaging", "wheel", "setuptools", "einops")
    .pip_install("torch==2.5.1", "causal-conv1d>=1.5.0", "mamba-ssm>=2.2.4", "flash-attn>=2.7.0",
                 extra_options="--no-build-isolation")
    .pip_install("torch==2.5.1", "transformers>=4.51.0,<5.0.0", "accelerate>=1.2.0", "bitsandbytes>=0.45.0",
                 "safetensors", "huggingface_hub>=0.27.0,<1.0.0", "nvidia-ml-py>=12.560.30", "scipy",
                 "sentencepiece", "protobuf")
    .env({"HF_HOME": HF_CACHE_DIR, "HF_XET_HIGH_PERFORMANCE": "1", "HF_XET_LOG_DIR": "/tmp/hf_xet_logs",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
app = modal.App(APP_NAME, image=image, secrets=[hf_secret])

MODELS = [
    ("Pure Transformer (7B)", "tiiuae/Falcon3-7B-Instruct"),
    ("Pure SSM / Mamba (7B)", "tiiuae/Falcon3-Mamba-7B-Instruct"),
    ("Parallel Hybrid (7B)", "tiiuae/Falcon-H1-7B-Instruct"),
]


def _union_ms(intervals: list[tuple[float, float]]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total / 1000.0  # us -> ms


@app.function(gpu="L4", cpu=4.0, memory=32768, volumes={CACHE_DIR: volume}, timeout=3600,
              single_use_containers=True)
def profile_decode(arch_label: str, model_id: str, ctx_len: int = 2048, decode_tokens: int = 33,
                   num_trials: int = 3) -> dict[str, Any]:
    import torch
    import transformers
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile, record_function
    from transformers import AutoModelForCausalLM

    try:
        volume.reload()
    except Exception:
        pass
    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda}
    for pkg in ("mamba_ssm", "causal_conv1d", "flash_attn"):
        try:
            versions[pkg] = __import__(pkg).__version__
        except Exception as e:
            versions[pkg] = f"missing: {e}"

    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", trust_remote_code=True,
                                                 dtype=torch.bfloat16).eval()
    # Same synthetic prompt recipe as Phase 1 decode runs.
    ids = torch.tensor([[10000 + ((i * 13) % 8000) for i in range(ctx_len)]], device="cuda")
    mask = torch.ones_like(ids)

    def gen(n):
        with torch.no_grad():
            return model.generate(ids, attention_mask=mask, max_new_tokens=n, min_new_tokens=n,
                                  do_sample=False, use_cache=True, pad_token_id=0)

    gen(8)
    torch.cuda.synchronize()

    # 1) Unprofiled decode wall time: (t(n) - t(1)) / (n - 1), CUDA events.
    def timed(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        gen(n)
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b)

    per_tok = []
    for _ in range(num_trials):
        t1, tn = timed(1), timed(decode_tokens)
        per_tok.append((tn - t1) / (decode_tokens - 1))

    # 2) Profiled run: mark each forward so decode steps can be separated from prefill.
    orig_forward = model.forward

    def marked_forward(*a, **k):
        with record_function("fwd_step"):
            return orig_forward(*a, **k)

    model.forward = marked_forward
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        gen(decode_tokens)
        torch.cuda.synchronize()
    model.forward = orig_forward

    evs = prof.events()
    steps = sorted((e for e in evs if e.name == "fwd_step" and e.device_type == DeviceType.CPU),
                   key=lambda e: e.time_range.start)
    # Exclude the fwd_step annotation, which the profiler mirrors onto the GPU timeline
    # (as a gpu_user_annotation spanning the whole step). See src/analyze_eager_traces.py.
    kernels = [e for e in evs if e.device_type == DeviceType.CUDA and e.name != "fwd_step"
               and e.time_range.end > e.time_range.start]
    launches = [e for e in evs if e.device_type == DeviceType.CPU and e.name in ("cudaLaunchKernel", "cuLaunchKernel",
                                                                                 "cudaLaunchKernelExC")]
    n_dec = len(steps) - 1  # step 0 = prefill
    t0 = steps[1].time_range.start  # first decode forward (CPU)
    dec_kernels = [k for k in kernels if k.time_range.start >= t0]
    t_end = max(k.time_range.end for k in dec_kernels)
    busy_ms = _union_ms([(k.time_range.start, k.time_range.end) for k in dec_kernels])
    span_ms = (t_end - t0) / 1000.0
    prefill_kernels = [k for k in kernels if k.time_range.start < t0]
    cpu_step_ms = [(s.time_range.end - s.time_range.start) / 1000.0 for s in steps[1:]]

    # Top kernels in decode by total time (names shortened).
    agg: dict[str, list[float]] = {}
    for k in dec_kernels:
        agg.setdefault(k.name[:90], []).append((k.time_range.end - k.time_range.start) / 1000.0)
    top = sorted(((n, len(v), round(sum(v), 2)) for n, v in agg.items()), key=lambda x: -x[2])[:15]

    tpot = statistics.mean(per_tok)
    out = {
        "arch_label": arch_label, "model_id": model_id, "context_length": ctx_len, "batch_size": 1,
        "decode_tokens": decode_tokens, "num_trials": num_trials, "versions": versions,
        "unprofiled_tpot_ms": round(tpot, 3),
        "unprofiled_tpot_std_ms": round(statistics.stdev(per_tok), 3) if len(per_tok) > 1 else 0.0,
        "unprofiled_decode_tok_per_s": round(1000.0 / tpot, 3),
        "profiled_decode_steps": n_dec,
        "profiled_wall_ms_per_step": round(span_ms / n_dec, 3),
        "gpu_busy_ms_per_step": round(busy_ms / n_dec, 3),
        "gpu_busy_fraction_profiled": round(busy_ms / span_ms, 4),
        # Busy time vs the UNprofiled wall time: idle share without profiler overhead.
        "gpu_idle_fraction_unprofiled": round(max(0.0, 1 - (busy_ms / n_dec) / tpot), 4),
        "kernels_per_step": round(len(dec_kernels) / n_dec, 1),
        "launch_calls_per_step": round(sum(1 for l in launches if l.time_range.start >= t0) / n_dec, 1),
        "mean_kernel_us": round(1000.0 * busy_ms / max(len(dec_kernels), 1), 2),
        "cpu_forward_ms_per_step_profiled": round(statistics.mean(cpu_step_ms), 3),
        "prefill_kernels": len(prefill_kernels),
        "top_decode_kernels": [{"name": n, "count": c, "total_ms": t} for n, c, t in top],
    }
    print(json.dumps({k: v for k, v in out.items() if k != "top_decode_kernels"}, indent=1))
    try:
        d = Path(f"{CACHE_DIR}/results/phase2")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"e4_profiler_{model_id.split('/')[-1]}.json").write_text(json.dumps(out), encoding="utf-8")
        prof.export_chrome_trace(f"/tmp/trace.json")
        import gzip
        import shutil

        with open("/tmp/trace.json", "rb") as f_in, gzip.open(d / f"e4_trace_{model_id.split('/')[-1]}.json.gz", "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        volume.commit()
    except Exception as e:
        print(f"[warn] volume save failed: {e}")
    return out


@app.local_entrypoint()
def main():
    rows = list(profile_decode.starmap([(l, m) for l, m in MODELS], return_exceptions=True))
    clean = [r if isinstance(r, dict) else {"status": "exception", "error": str(r)[:2000]} for r in rows]
    out = Path("results/phase2/e4_eager_profiler.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")
    print("model                        TPOT ms  GPU busy ms/step  idle %  kernels/step  launches/step")
    for r in clean:
        if "error" in r:
            print("  ERROR", r["error"][:400])
            continue
        print(f"{r['model_id'].split('/')[-1]:28s} {r['unprofiled_tpot_ms']:7.2f}  {r['gpu_busy_ms_per_step']:16.2f}  "
              f"{100 * r['gpu_idle_fraction_unprofiled']:5.1f}  {r['kernels_per_step']:12.1f}  {r['launch_calls_per_step']:13.1f}")
