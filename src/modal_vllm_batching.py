"""
Phase 2: Batched vLLM Serving on NVIDIA L4 (capacity probe + batch-size sweep)
==============================================================================
See PHASE2_PLAN.md. Stages:

  smoke     E0: Falcon-H1-7B, ctx=2048, B in {1, 8}, Phase 1 engine settings
            (max_num_seqs=8, max_model_len=8384). B=1 should reproduce Phase 1
            (16.42 tok/s, 4.39 J/tok) within ~2%.
  capacity  E1: per model x ctx in {2048, 8192, 16384}: engine init only, record
            vLLM's KV/state cache size and max concurrency. No generation:
            vLLM v1 queues over-capacity requests, so preemptions can't test it.
  sweep     E2: batch-size sweep (B up to measured capacity), n=5 trials.

vLLM is pinned to 0.32.0, the version Phase 1 actually ran
(see results/benchmark_vllm_mfu.json -> environment).

Usage:
  modal run src/modal_vllm_batching.py --stage smoke
  modal run src/modal_vllm_batching.py --stage capacity
"""
import json
import math
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "tii-falcon-vllm-batching"
VOLUME_NAME = "tii-falcon-cache"
CACHE_DIR = "/cache"
HF_CACHE_DIR = f"{CACHE_DIR}/hf"
VLLM_VERSION = "0.32.0"

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install(
        f"vllm=={VLLM_VERSION}",
        "nvidia-ml-py>=12.560.30",
        "huggingface_hub>=0.27.0",
        "scipy",
        "sentencepiece",
        "protobuf",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "HF_HOME": HF_CACHE_DIR,
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_XET_LOG_DIR": "/tmp/hf_xet_logs",
            "VLLM_LOGGING_LEVEL": "INFO",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
    )
    .run_commands(
        "find /usr/local/lib/python3.11/site-packages/flashinfer -name '*.py' "
        "-exec sed -i 's/--compress-mode=size//g' {} + || true"
    )
    .add_local_file(
        "src/vllm_energy_mfu_profiler.py",
        remote_path="/root/vllm_energy_mfu_profiler.py",
    )
    .add_local_file("src/build_parallel_prompt_set.py", remote_path="/root/build_parallel_prompt_set.py")
    .add_local_file("src/mixed_language_tokens.py", remote_path="/root/mixed_language_tokens.py")
    .add_local_file("data/parallel_prompts/manifest.json", remote_path="/root/parallel_manifest.json")
    # E4 reads EVAL_QUALITY_CORPUS from here with ast (the module itself is never imported)
    .add_local_file("src/modal_benchmark.py", remote_path="/root/phase1_benchmark_src.py")
)

app = modal.App(APP_NAME, image=vllm_image, secrets=[hf_secret])

# (label, model_id, weights MiB) -- same weights figures as Phase 1
SEVEN_B_TRIAD = [
    ("Pure Transformer (7B)", "tiiuae/Falcon3-7B-Instruct", 14220.4),
    ("Pure SSM / Mamba (7B)", "tiiuae/Falcon3-Mamba-7B-Instruct", 13896.7),
    ("Parallel Hybrid (7B)", "tiiuae/Falcon-H1-7B-Instruct", 14477.3),
]
DECODE_TOKENS = 128
GPU_MEM_UTIL = 0.92


def _mean_std(vals: list[float], ndigits: int = 4) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(m, ndigits), round(s, ndigits)


def _synthetic_prompts(ctx_len: int, batch: int, trial: int, phase: str) -> list[dict[str, Any]]:
    """Distinct synthetic token-ID prompts. Sequence 0 uses the exact Phase 1
    formula so B=1 is directly comparable; sequences >0 are offset."""
    mult = 7 if phase == "ttft" else 13
    base = (200 if phase == "ttft" else 10000) + trial * 1500
    prompts = []
    for j in range(batch):
        ids = [base + ((i * mult + j * 131) % 8000) for i in range(ctx_len)]
        prompts.append({"prompt_token_ids": ids})
    return prompts


def _env_metadata(profiler, model_revision: str) -> dict[str, Any]:
    import torch
    import transformers
    import vllm

    return {
        "model_revision": model_revision,
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "nvidia_driver_version": profiler.driver_version,
        "gpu_name": profiler.gpu_name,
        "memory_type": profiler.gpu_spec.memory_type,
        "peak_mem_bw_gbps": profiler.gpu_spec.peak_mem_bw_gbps,
        "peak_bf16_tflops": profiler.gpu_spec.peak_bf16_tflops,
    }


def _model_revision(model_id: str, hf_config) -> str:
    from huggingface_hub import HfApi

    rev = getattr(hf_config, "_commit_hash", None) or "main"
    try:
        info = HfApi(token=os.environ.get("HF_TOKEN")).model_info(model_id)
        if info.sha:
            rev = info.sha
    except Exception:
        pass
    return rev


def _build_llm(model_id: str, max_model_len: int, max_num_seqs: int, quant: dict[str, Any] | None = None,
               gpu_mem_util: float | None = None):
    from vllm import LLM

    quant = dict(quant or {})
    model_id = quant.pop("model", model_id)  # pre-quantized checkpoint (E4b)
    kwargs: dict[str, Any] = {
        **quant,
        "model": model_id,
        "trust_remote_code": True,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_model_len,
        "gpu_memory_utilization": gpu_mem_util or GPU_MEM_UTIL,
        "enforce_eager": False,
        "enable_prefix_caching": False,
        "disable_log_stats": False,
    }
    return LLM(**kwargs)


class _LogCapture:
    """Tees sys.stdout/sys.stderr and keeps vLLM lines about KV/state cache size.

    Must be installed before vLLM configures logging: vLLM's dictConfig binds its
    StreamHandler to whatever sys.stdout is at that moment, and replaces handlers
    on the "vllm" logger, so a logging.Handler added beforehand never fires."""

    KEYS = ("Maximum concurrency", "KV cache size", "Mamba cache blocks")

    def __init__(self):
        import sys

        self.lines: list[str] = []
        outer = self

        class Tee:
            def __init__(self, inner):
                self.inner = inner

            def write(self, data):
                if any(k in data for k in outer.KEYS):
                    outer.lines.extend(l for l in data.splitlines() if any(k in l for k in outer.KEYS))
                return self.inner.write(data)

            def __getattr__(self, name):
                return getattr(self.inner, name)

        sys.stdout = Tee(sys.stdout)
        sys.stderr = Tee(sys.stderr)


# ---------------------------------------------------------------------------
# E1: capacity probe
# ---------------------------------------------------------------------------
# single_use_containers: each probe gets a fresh GPU, so a failed engine's
# memory can never leak into the next probe (or its retry).
@app.function(gpu="L4", cpu=4.0, memory=32768, volumes={CACHE_DIR: volume}, timeout=3600,
              single_use_containers=True)
def run_capacity_probe(arch_label: str, model_id: str, ctx_len: int, max_num_seqs: int = 64,
                       gpu_mem_util: float = GPU_MEM_UTIL) -> dict[str, Any]:
    # Engine core in-process, and the tee installed before vLLM is imported.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    cap = _LogCapture()
    import gc
    import re
    import sys

    sys.path.insert(0, "/root")
    import torch
    from transformers import AutoConfig
    from vllm import SamplingParams

    try:
        volume.reload()
    except Exception:
        pass

    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    revision = _model_revision(model_id, hf_config)
    max_model_len = ctx_len + DECODE_TOKENS + 64

    row: dict[str, Any] = {
        "arch_label": arch_label,
        "model_id": model_id,
        "model_revision": revision,
        "context_length": ctx_len,
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "gpu_memory_utilization": gpu_mem_util,
    }
    t0 = time.perf_counter()
    try:
        llm = _build_llm(model_id, max_model_len, max_num_seqs, gpu_mem_util=gpu_mem_util)
    except Exception as e:  # record OOM / config errors as data
        err = f"{type(e).__name__}: {e}"[:2000]
        m = re.search(r"available Mamba cache blocks \((\d+)\)", err)
        if not m:
            row.update({"status": "init_failed", "error": err, "log_lines": cap.lines})
            return row
        # Hybrid/SSM: CUDA-graph capture needs max_num_seqs <= Mamba blocks. A failed
        # engine's GPU memory can't be freed in-process, so the caller retries in a
        # fresh container with this value.
        row.update({"status": "retry", "error": err, "retry_max_num_seqs": int(m.group(1)),
                    "log_lines": cap.lines})
        return row
    row["engine_init_s"] = round(time.perf_counter() - t0, 1)

    free_b, total_b = torch.cuda.mem_get_info()
    row["gpu_free_mib_after_init"] = round(free_b / 2**20, 1)
    row["gpu_total_mib"] = round(total_b / 2**20, 1)

    cache_cfg: dict[str, Any] = {}
    try:
        cc = llm.llm_engine.vllm_config.cache_config
        for k in ("num_gpu_blocks", "block_size", "mamba_page_size_padded", "cache_dtype"):
            if hasattr(cc, k):
                v = getattr(cc, k)
                cache_cfg[k] = v if isinstance(v, (int, float, str, type(None))) else str(v)
    except Exception as e:
        cache_cfg["error"] = str(e)[:300]
    row["cache_config"] = cache_cfg
    row["log_lines"] = cap.lines

    reported = None
    kv_tokens = None
    for line in cap.lines:
        m = re.search(r"[Mm]aximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)", line)
        if m:
            reported = float(m.group(2))
        m2 = re.search(r"KV cache size:\s*([\d,]+)\s*tokens", line)
        if m2:
            kv_tokens = int(m2.group(1).replace(",", ""))
    row["reported_max_concurrency"] = reported
    row["reported_kv_cache_tokens"] = kv_tokens

    # No empirical "preemption" check: vLLM v1 queues requests that do not fit
    # rather than preempting them, so a preemption counter cannot detect
    # over-capacity. E2 checks capacity via throughput scaling instead.
    row["effective_max_concurrency"] = None if reported is None else min(reported, max_num_seqs)
    row["status"] = "ok"

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[capacity] {model_id} ctx={ctx_len}: reported={reported} kv_tokens={kv_tokens} "
          f"max_num_seqs={max_num_seqs} cache={cache_cfg}")
    return row


# ---------------------------------------------------------------------------
# E0 / E2: batch-size sweep
# ---------------------------------------------------------------------------
@app.function(gpu="L4", cpu=4.0, memory=32768, volumes={CACHE_DIR: volume}, timeout=3 * 3600,
              single_use_containers=True)
def run_batch_sweep(
    arch_label: str,
    model_id: str,
    weights_vram_mb: float,
    ctx_len: int,
    batch_sizes: list[int],
    num_trials: int = 5,
    max_num_seqs: int = 8,
    max_model_len: int | None = None,
    warmups: int = 3,
    capacity: float | None = None,
    tag: str = "",
) -> dict[str, Any]:
    import gc
    import sys

    sys.path.insert(0, "/root")
    import torch
    from transformers import AutoConfig
    from vllm import SamplingParams
    from vllm_energy_mfu_profiler import VLLMEnergyMFUProfiler, build_architecture_profile

    try:
        volume.reload()
    except Exception:
        pass

    profiler = VLLMEnergyMFUProfiler(device_index=0, poll_interval_s=0.02)
    idle_w = profiler.calibrate_idle_floor(duration_s=2.5)

    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    revision = _model_revision(model_id, hf_config)
    weights_bytes = int(weights_vram_mb * 2**20)
    arch = build_architecture_profile(
        model_id=model_id, hf_config=hf_config, weights_vram_bytes=weights_bytes, precision="bf16"
    )
    env = _env_metadata(profiler, revision)
    max_model_len = max_model_len or (ctx_len + DECODE_TOKENS + 64)
    llm = _build_llm(model_id, max_model_len, max_num_seqs)

    # Warm up at the target context (Phase 1 used one short warmup, which left
    # TTFT warmup spikes at some contexts).
    wp = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    for w in range(warmups):
        _ = llm.generate([{"prompt_token_ids": [100 + ((i * 3 + w) % 8000) for i in range(ctx_len)]}], wp, use_tqdm=False)
    torch.cuda.synchronize()

    profiler.start()
    time.sleep(1.5)
    post_idle_w = round(profiler.stop_raw()["mean_watts"], 2)

    records: list[dict[str, Any]] = []
    raw_traces: list[dict[str, Any]] = []
    for B in batch_sizes:
        if B > max_num_seqs:
            continue
        acc: dict[str, list[float]] = {k: [] for k in (
            "ttft", "tps", "tpot", "jt", "jd", "bw", "mbu", "mfu", "mw", "pw", "dur")}
        for trial in range(num_trials):
            prefill = SamplingParams(temperature=0.0, max_tokens=1, min_tokens=1, ignore_eos=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = llm.generate(_synthetic_prompts(ctx_len, B, trial, "ttft"), prefill, use_tqdm=False)
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            gen = SamplingParams(temperature=0.0, max_tokens=DECODE_TOKENS, min_tokens=DECODE_TOKENS, ignore_eos=True)
            torch.cuda.synchronize()
            profiler.start()
            _ = llm.generate(_synthetic_prompts(ctx_len, B, trial, "decode"), gen, use_tqdm=False)
            torch.cuda.synchronize()
            raw = profiler.stop_raw()

            decode_s = max(raw["duration_s"] - ttft_ms / 1000.0, 1e-4)
            rep = profiler.compute_report(
                raw_stats={
                    "duration_s": decode_s,
                    "mean_watts": raw["mean_watts"],
                    "peak_watts": raw["peak_watts"],
                    "total_joules": raw["mean_watts"] * decode_s,
                },
                arch=arch,
                weights_vram_bytes=weights_bytes,
                engine="vllm_cudagraph",
                precision="bf16",
                context_length=ctx_len,
                decode_tokens=DECODE_TOKENS - 1,
                batch_size=B,
            )
            for k, v in (("ttft", ttft_ms), ("tps", rep.decode_tok_per_s), ("tpot", rep.tpot_ms),
                         ("jt", rep.joules_per_token_total), ("jd", rep.joules_per_token_dynamic),
                         ("bw", rep.achieved_mem_bw_gbps), ("mbu", rep.mbu_pct), ("mfu", rep.mfu_pct),
                         ("mw", rep.mean_watts), ("pw", rep.peak_watts), ("dur", rep.duration_s)):
                acc[k].append(v)
            if trial == 0:
                raw_traces.append({
                    "model_id": model_id, "context_length": ctx_len, "batch_size": B,
                    "poll_interval_s": raw["poll_interval_s"],
                    "samples_rel_time_s": raw["samples_rel_time_s"], "samples_watts": raw["samples_watts"],
                })

        ms = {k: _mean_std(v, 4) for k, v in acc.items()}
        row = {
            "arch_label": arch_label,
            "model_id": model_id,
            "engine": "vllm_cudagraph",
            "precision": "bf16",
            "context_length": ctx_len,
            "batch_size": B,
            "decode_tokens": DECODE_TOKENS - 1,
            "num_trials": num_trials,
            "max_num_seqs": max_num_seqs,
            "max_model_len": max_model_len,
            "batch_prefill_ms": ms["ttft"][0], "batch_prefill_std_ms": ms["ttft"][1],
            "agg_decode_tok_per_s": ms["tps"][0], "agg_decode_tok_per_s_std": ms["tps"][1],
            "per_seq_decode_tok_per_s": round(ms["tps"][0] / B, 3),
            "tpot_ms": ms["tpot"][0], "tpot_std_ms": ms["tpot"][1],
            "joules_per_token_total": ms["jt"][0], "joules_per_token_total_std": ms["jt"][1],
            "joules_per_token_dynamic": ms["jd"][0], "joules_per_token_dynamic_std": ms["jd"][1],
            "mean_watts": ms["mw"][0], "mean_watts_std": ms["mw"][1],
            "peak_watts": round(max(acc["pw"]), 2),
            "idle_watts": round(idle_w, 2), "post_load_idle_watts": post_idle_w,
            "achieved_mem_bw_gbps": ms["bw"][0], "mbu_pct": ms["mbu"][0], "mbu_pct_std": ms["mbu"][1],
            "mfu_pct": ms["mfu"][0],
            "analytical_persistent_state_mb": round(arch.analytical_persistent_state_mb(ctx_len, batch_size=B), 1),
            "e1_max_concurrency": capacity,
            "over_capacity": None if capacity is None else B > math.floor(capacity),
            "environment": env,
        }
        records.append(row)
        print(f"  [{model_id.split('/')[1]} ctx={ctx_len} B={B:3d}] prefill={ms['ttft'][0]:8.1f}ms "
              f"agg={ms['tps'][0]:7.2f}±{ms['tps'][1]:.2f} tok/s  J/tok={ms['jt'][0]:.4f}±{ms['jt'][1]:.4f} "
              f"W={ms['mw'][0]:.1f} MBU={ms['mbu'][0]:.1f}% over_cap={row['over_capacity']}")

    profiler.shutdown()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    out = {"records": records, "raw_traces": raw_traces}
    if tag:  # persist on the volume so results survive a dropped local client
        try:
            d = Path(f"{CACHE_DIR}/results/phase2")
            d.mkdir(parents=True, exist_ok=True)
            (d / f"e2_{tag}.json").write_text(json.dumps(out), encoding="utf-8")
            volume.commit()
        except Exception as e:
            print(f"[warn] volume save failed: {e}")
    return out


# ---------------------------------------------------------------------------
# E3: content-matched English/Arabic documents (FLORES+ parallel text)
# ---------------------------------------------------------------------------
@app.function(gpu="L4", cpu=4.0, memory=32768, volumes={CACHE_DIR: volume}, timeout=3 * 3600,
              single_use_containers=True)
def run_content_matched(arch_label: str, model_id: str, group: str, num_trials: int = 3,
                        max_num_seqs: int = 64, tag: str = "") -> dict[str, Any]:
    """Serve one group of parallel documents (all submitted at once) in each language.
    Per language and trial, the SAME prompts run three times:
      max_tokens=1 (prefill), 64 and 128 (decode by differencing, as in E2b).
    Reports energy per document, per 1K input characters, and decode energy per
    generated character. Prompt token counts come from vLLM itself."""
    import gc
    import sys

    sys.path.insert(0, "/root")
    import torch
    from transformers import AutoConfig
    from vllm import SamplingParams
    from build_parallel_prompt_set import load_documents
    from vllm_energy_mfu_profiler import VLLMEnergyMFUProfiler

    try:
        volume.reload()
    except Exception:
        pass
    manifest = json.loads(Path("/root/parallel_manifest.json").read_text(encoding="utf-8"))
    docs = [d for d in load_documents(manifest, cache_dir=HF_CACHE_DIR) if d["group"] == group]
    max_prompt = max(dd[f"{lang}_prompt_tokens"][model_id]
                     for dd in manifest["documents"] if dd["group"] == group for lang in ("ar", "en"))
    max_model_len = max_prompt + 128 + 64

    profiler = VLLMEnergyMFUProfiler(device_index=0, poll_interval_s=0.02)
    idle_w = profiler.calibrate_idle_floor(duration_s=2.5)
    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    env = _env_metadata(profiler, _model_revision(model_id, hf_config))
    llm = _build_llm(model_id, max_model_len, max_num_seqs)
    _ = llm.generate([docs[0]["prompt"]] * 2, SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True),
                     use_tqdm=False)
    torch.cuda.synchronize()

    def timed(prompts, n_tok):
        sp = SamplingParams(temperature=0.0, max_tokens=n_tok, min_tokens=n_tok, ignore_eos=True)
        torch.cuda.synchronize()
        profiler.start()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        raw = profiler.stop_raw()
        return raw, outs

    rows = []
    for lang in ("ar", "en"):
        ld = sorted((d for d in docs if d["lang"] == lang), key=lambda d: d["doc_idx"])
        prompts = [d["prompt"] for d in ld]
        n = len(prompts)
        in_chars = sum(d["chars"] for d in ld)
        acc: dict[str, list[float]] = {k: [] for k in (
            "pre_s", "pre_j", "dec_tps", "dec_j_tok", "dec_j_char", "e2e_s", "e2e_j", "gen_chars_long")}
        prompt_tokens = None
        for trial in range(num_trials):
            order = (1, 64, 128) if trial % 2 == 0 else (128, 64, 1)
            res = {k: timed(prompts, k) for k in order}
            (rp, op), (rs, os_), (rl, ol) = res[1], res[64], res[128]
            prompt_tokens = sum(len(o.prompt_token_ids) for o in ol)
            dt = max(rl["duration_s"] - rs["duration_s"], 1e-4)
            de = rl["total_joules"] - rs["total_joules"]
            chars_long = sum(len(o.outputs[0].text) for o in ol)
            chars_short = sum(len(o.outputs[0].text) for o in os_)
            acc["pre_s"].append(rp["duration_s"])
            acc["pre_j"].append(rp["total_joules"])
            acc["dec_tps"].append(n * 64 / dt)
            acc["dec_j_tok"].append(de / (n * 64))
            acc["dec_j_char"].append(de / max(chars_long - chars_short, 1))
            acc["e2e_s"].append(rl["duration_s"])
            acc["e2e_j"].append(rl["total_joules"])
            acc["gen_chars_long"].append(chars_long)
        ms = {k: _mean_std(v, 4) for k, v in acc.items()}
        row = {
            "arch_label": arch_label, "model_id": model_id, "group": group, "lang": lang,
            "n_docs": n, "input_chars_total": in_chars, "prompt_tokens_total": prompt_tokens,
            "input_chars_per_token": round(in_chars / max(prompt_tokens, 1), 3),
            "max_model_len": max_model_len, "max_num_seqs": max_num_seqs, "num_trials": num_trials,
            "prefill_s": ms["pre_s"][0], "prefill_j": ms["pre_j"][0],
            "prefill_j_per_1k_input_chars": round(ms["pre_j"][0] / in_chars * 1000, 4),
            "decode_tok_per_s": ms["dec_tps"][0], "decode_j_per_token": ms["dec_j_tok"][0],
            "decode_j_per_token_std": ms["dec_j_tok"][1],
            "decode_j_per_char": ms["dec_j_char"][0], "decode_j_per_char_std": ms["dec_j_char"][1],
            "e2e_s_128tok": ms["e2e_s"][0], "e2e_j_128tok": ms["e2e_j"][0], "e2e_j_128tok_std": ms["e2e_j"][1],
            "e2e_j_per_doc": round(ms["e2e_j"][0] / n, 3),
            "docs_per_hour": round(n / ms["e2e_s"][0] * 3600, 1),
            "generated_chars_128tok": ms["gen_chars_long"][0],
            "idle_watts": round(idle_w, 2), "environment": env,
        }
        rows.append(row)
        print(f"  [{model_id.split('/')[1]} {group} {lang}] tokens={prompt_tokens} prefill={ms['pre_s'][0]:.1f}s "
              f"e2e={ms['e2e_s'][0]:.1f}s {row['e2e_j_per_doc']:.1f} J/doc  decode {ms['dec_j_char'][0]:.4f} J/char")

    profiler.shutdown()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    out = {"records": rows}
    if tag:
        try:
            d = Path(f"{CACHE_DIR}/results/phase2")
            d.mkdir(parents=True, exist_ok=True)
            (d / f"e3_{tag}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            volume.commit()
        except Exception as e:
            print(f"[warn] volume save failed: {e}")
    return out


# ---------------------------------------------------------------------------
# E3m: mixed Arabic-English documents (same FLORES+ sentences, per-sentence language mix)
# ---------------------------------------------------------------------------
@app.function(gpu="L4", cpu=4.0, memory=32768, volumes={CACHE_DIR: volume}, timeout=3 * 3600,
              single_use_containers=True)
def run_mixed_content(arch_label: str, model_id: str, group: str, shares: list[float],
                      num_trials: int = 3, max_num_seqs: int = 64, tag: str = "") -> dict[str, Any]:
    """Same protocol as run_content_matched, but each document picks every sentence in
    Arabic or English (interleaved layout) so that `share` of the sentences are Arabic.
    share=0 and share=1 reproduce the E3 English and Arabic documents (internal control).
    The instruction is in the majority language (English at 50%)."""
    import gc
    import sys

    sys.path.insert(0, "/root")
    import torch
    from transformers import AutoConfig
    from vllm import SamplingParams
    from build_parallel_prompt_set import INSTRUCTION, _join, _load_sentences
    from mixed_language_tokens import arabic_mask
    from vllm_energy_mfu_profiler import VLLMEnergyMFUProfiler

    try:
        volume.reload()
    except Exception:
        pass
    manifest = json.loads(Path("/root/parallel_manifest.json").read_text(encoding="utf-8"))
    sents = _load_sentences(os.environ.get("HF_TOKEN"), HF_CACHE_DIR)
    mdocs = sorted((d for d in manifest["documents"] if d["group"] == group), key=lambda d: d["doc_idx"])
    max_prompt = max(d["ar_prompt_tokens"][model_id] for d in mdocs)  # pure Arabic is the longest mix
    max_model_len = max_prompt + 128 + 64

    def build(share: float) -> tuple[list[str], int]:
        lang = "ar" if share > 0.5 else "en"
        prompts, chars = [], 0
        for d in mdocs:
            keys = [(k[0], int(k[1])) for k in d["sentence_keys"]]
            mask = arabic_mask(len(keys), share, "interleaved")
            text = _join([sents["ar" if a else "en"][k] for k, a in zip(keys, mask)])
            chars += len(text)
            prompts.append(text + INSTRUCTION[lang])
        return prompts, chars

    profiler = VLLMEnergyMFUProfiler(device_index=0, poll_interval_s=0.02)
    idle_w = profiler.calibrate_idle_floor(duration_s=2.5)
    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    env = _env_metadata(profiler, _model_revision(model_id, hf_config))
    llm = _build_llm(model_id, max_model_len, max_num_seqs)
    _ = llm.generate([build(0.5)[0][0]] * 2, SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True),
                     use_tqdm=False)
    torch.cuda.synchronize()

    def timed(prompts, n_tok):
        sp = SamplingParams(temperature=0.0, max_tokens=n_tok, min_tokens=n_tok, ignore_eos=True)
        torch.cuda.synchronize()
        profiler.start()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        raw = profiler.stop_raw()
        return raw, outs

    rows = []
    for share in shares:
        prompts, in_chars = build(share)
        n = len(prompts)
        acc: dict[str, list[float]] = {k: [] for k in ("pre_s", "pre_j", "dec_j_tok", "e2e_s", "e2e_j")}
        prompt_tokens = None
        for trial in range(num_trials):
            order = (1, 128) if trial % 2 == 0 else (128, 1)
            res = {k: timed(prompts, k) for k in order}
            (rp, _op), (rl, ol) = res[1], res[128]
            prompt_tokens = sum(len(o.prompt_token_ids) for o in ol)
            acc["pre_s"].append(rp["duration_s"])
            acc["pre_j"].append(rp["total_joules"])
            acc["dec_j_tok"].append((rl["total_joules"] - rp["total_joules"]) / (n * 127))
            acc["e2e_s"].append(rl["duration_s"])
            acc["e2e_j"].append(rl["total_joules"])
        ms = {k: _mean_std(v, 4) for k, v in acc.items()}
        row = {
            "arch_label": arch_label, "model_id": model_id, "group": group, "arabic_share": share,
            "n_docs": n, "input_chars_total": in_chars, "prompt_tokens_total": prompt_tokens,
            "max_model_len": max_model_len, "max_num_seqs": max_num_seqs, "num_trials": num_trials,
            "prefill_s": ms["pre_s"][0], "prefill_s_std": ms["pre_s"][1],
            "prefill_j": ms["pre_j"][0], "prefill_j_std": ms["pre_j"][1],
            "decode_j_per_token": ms["dec_j_tok"][0],
            "e2e_s_128tok": ms["e2e_s"][0], "e2e_j_128tok": ms["e2e_j"][0], "e2e_j_128tok_std": ms["e2e_j"][1],
            "e2e_j_per_doc": round(ms["e2e_j"][0] / n, 3),
            "docs_per_hour": round(n / ms["e2e_s"][0] * 3600, 1),
            "idle_watts": round(idle_w, 2), "environment": env,
        }
        rows.append(row)
        print(f"  [{model_id.split('/')[1]} {group} ar={share:.2f}] tokens={prompt_tokens} "
              f"prefill={ms['pre_s'][0]:.1f}s e2e={ms['e2e_s'][0]:.1f}s {row['e2e_j_per_doc']:.1f} J/doc")

    profiler.shutdown()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    out = {"records": rows}
    if tag:
        try:
            d = Path(f"{CACHE_DIR}/results/phase3")
            d.mkdir(parents=True, exist_ok=True)
            (d / f"e3m_{tag}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            volume.commit()
        except Exception as e:
            print(f"[warn] volume save failed: {e}")
    return out


# ---------------------------------------------------------------------------
# E5: tail latency under open-loop Poisson arrivals (async engine)
# ---------------------------------------------------------------------------
@app.function(gpu="L4", cpu=4.0, memory=32768, volumes={CACHE_DIR: volume}, timeout=3 * 3600,
              single_use_containers=True)
def run_latency(arch_label: str, model_id: str, ctx_len: int, abs_rates: list[float],
                rel_rates: list[float], n_req: int, repeats: int, n_cal: int = 32,
                max_num_seqs: int = 64, tag: str = "") -> dict[str, Any]:
    """Requests of ctx_len synthetic tokens and 128 generated tokens arrive as a Poisson process.
    Always starts with a burst calibration (n_cal requests at t=0, repeated twice): saturation
    throughput in req/s. Then, for each rate (abs_rates in req/s; rel_rates as a fraction of the
    measured burst throughput), runs `repeats` open-loop runs of n_req requests. Latency is measured
    client-side from each request's scheduled arrival: TTFT = first token, TPOT = mean gap after it,
    E2E = last token. Energy is the NVML counter over the whole run window (idle gaps included)."""
    import asyncio
    import gc
    import sys

    sys.path.insert(0, "/root")
    import torch
    from transformers import AutoConfig
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    try:
        from vllm.v1.engine.async_llm import AsyncLLM
    except ImportError:  # pragma: no cover
        from vllm import AsyncLLMEngine as AsyncLLM
    from vllm_energy_mfu_profiler import VLLMEnergyMFUProfiler

    try:
        volume.reload()
    except Exception:
        pass
    profiler = VLLMEnergyMFUProfiler(device_index=0, poll_interval_s=0.02)
    idle_w = profiler.calibrate_idle_floor(duration_s=2.5)
    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    env = _env_metadata(profiler, _model_revision(model_id, hf_config))
    max_model_len = ctx_len + DECODE_TOKENS + 64
    sp = SamplingParams(temperature=0.0, max_tokens=DECODE_TOKENS, min_tokens=DECODE_TOKENS,
                        ignore_eos=True, output_kind=RequestOutputKind.DELTA)

    def prompt_ids(uid: int) -> list[int]:
        return [300 + ((i * 7 + uid * 131) % 8000) for i in range(ctx_len)]

    async def main_async() -> dict[str, Any]:
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=model_id, trust_remote_code=True, dtype="bfloat16", max_model_len=max_model_len,
            max_num_seqs=max_num_seqs, max_num_batched_tokens=max_model_len,
            gpu_memory_utilization=GPU_MEM_UTIL, enforce_eager=False, enable_prefix_caching=False,
            disable_log_stats=False))
        counter = [0]

        async def one(offset: float, t0: float) -> dict[str, float]:
            counter[0] += 1
            uid = counter[0]
            await asyncio.sleep(max(0.0, t0 + offset - time.perf_counter()))
            first = last = None
            n_tok = 0
            async for out in engine.generate({"prompt_token_ids": prompt_ids(uid)}, sp, f"r{uid}"):
                now = time.perf_counter()
                k = len(out.outputs[0].token_ids)
                if k and first is None:
                    first = now
                n_tok += k
                last = now
            arrive = t0 + offset
            return {"offset_s": round(offset, 4), "ttft_s": round(first - arrive, 4),
                    "e2e_s": round(last - arrive, 4),
                    "tpot_s": round((last - first) / max(n_tok - 1, 1), 5), "tokens": n_tok}

        async def run_once(offsets: list[float]) -> tuple[list[dict[str, float]], dict[str, Any]]:
            torch.cuda.synchronize()
            t0 = time.perf_counter() + 0.05
            profiler.start()
            reqs = await asyncio.gather(*[one(o, t0) for o in offsets])
            torch.cuda.synchronize()
            raw = profiler.stop_raw()
            return list(reqs), raw

        # warm-up (graph capture is done at init; this warms the scheduler/allocator)
        await run_once([0.0] * 4)

        # burst calibration: saturation throughput
        burst = []
        for _ in range(2):
            reqs, raw = await run_once([0.0] * n_cal)
            burst.append({"req_per_s": n_cal / raw["duration_s"], "duration_s": raw["duration_s"],
                          "total_joules": raw["total_joules"],
                          "j_per_token": raw["total_joules"] / (n_cal * DECODE_TOKENS)})
        sat = sum(b["req_per_s"] for b in burst) / len(burst)
        print(f"  [{model_id.split('/')[1]} ctx={ctx_len}] burst saturation {sat:.3f} req/s "
              f"({[round(b['req_per_s'], 3) for b in burst]})")

        runs = []
        rates = [float(r) for r in abs_rates] + [round(sat * f, 4) for f in rel_rates]
        for rate in rates:
            for rep in range(repeats):
                rng = random.Random(1000 * ctx_len + int(rate * 1000) * 10 + rep)
                t, offsets = 0.0, []
                for _ in range(n_req):
                    t += rng.expovariate(rate)
                    offsets.append(t)
                reqs, raw = await run_once(offsets)
                ttft = sorted(r["ttft_s"] for r in reqs)
                e2e = sorted(r["e2e_s"] for r in reqs)
                p95 = lambda v: v[min(len(v) - 1, math.ceil(0.95 * len(v)) - 1)]  # noqa: E731
                runs.append({
                    "rate_req_s": rate, "load_vs_burst": round(rate / sat, 3), "repeat": rep, "n_req": n_req,
                    "duration_s": round(raw["duration_s"], 2), "total_joules": round(raw["total_joules"], 1),
                    "mean_watts": round(raw["mean_watts"], 2),
                    "j_per_token_window": round(raw["total_joules"] / (n_req * DECODE_TOKENS), 4),
                    "achieved_req_per_s": round(n_req / raw["duration_s"], 4),
                    "ttft_p50_s": ttft[len(ttft) // 2], "ttft_p95_s": p95(ttft),
                    "e2e_p50_s": e2e[len(e2e) // 2], "e2e_p95_s": p95(e2e),
                    "requests": reqs,
                })
                print(f"  [{model_id.split('/')[1]} ctx={ctx_len}] rate={rate:.3f} ({rate / sat:.2f}x) rep={rep} "
                      f"ttft p50/p95={runs[-1]['ttft_p50_s']:.2f}/{runs[-1]['ttft_p95_s']:.2f}s "
                      f"e2e p95={runs[-1]['e2e_p95_s']:.1f}s J/tok={runs[-1]['j_per_token_window']:.3f} "
                      f"dur={raw['duration_s']:.0f}s")
        engine.shutdown()
        return {"burst": burst, "sat_req_per_s": sat, "runs": runs}

    res = asyncio.run(main_async())
    profiler.shutdown()
    gc.collect()
    torch.cuda.empty_cache()
    out = {"arch_label": arch_label, "model_id": model_id, "context_length": ctx_len,
           "decode_tokens": DECODE_TOKENS, "max_num_seqs": max_num_seqs, "n_req": n_req, "repeats": repeats,
           "idle_watts": round(idle_w, 2), "environment": env, **res}
    if tag:
        try:
            d = Path(f"{CACHE_DIR}/results/phase3")
            d.mkdir(parents=True, exist_ok=True)
            (d / f"e5_{tag}.json").write_text(json.dumps(out), encoding="utf-8")
            volume.commit()
        except Exception as e:
            print(f"[warn] volume save failed: {e}")
    return out


# ---------------------------------------------------------------------------
# E2b: decode measured by differencing two decode lengths (independent review fix)
# ---------------------------------------------------------------------------
@app.function(gpu="L4", cpu=4.0, memory=32768, volumes={CACHE_DIR: volume}, timeout=4 * 3600,
              single_use_containers=True)
def run_decode_diff(
    arch_label: str,
    model_id: str,
    ctx_len: int,
    batch_sizes: list[int],
    num_trials: int,
    max_num_seqs: int,
    capacity: float,
    tag: str,
    short_tokens: int = 64,
    long_tokens: int = 128,
    warmups: int = 3,
) -> dict[str, Any]:
    """For each B, run the SAME prompts twice: max_tokens=short and =long.
    Prefill work, decode piggybacked on prefill chunks, and the staggered tail
    are identical in both runs, so (long - short) isolates (long-short) decode
    steps at full batch B:
        decode tok/s = B*(long-short) / (t_long - t_short)
        decode J/tok = (E_long - E_short) / (B*(long-short))
    Energy uses NVML's hardware energy counter (falls back to mean W x time).
    End-to-end figures come from the long run alone (prefill included)."""
    import gc
    import sys

    sys.path.insert(0, "/root")
    import torch
    from transformers import AutoConfig
    from vllm import SamplingParams
    from vllm_energy_mfu_profiler import VLLMEnergyMFUProfiler

    try:
        volume.reload()
    except Exception:
        pass
    profiler = VLLMEnergyMFUProfiler(device_index=0, poll_interval_s=0.02)
    idle_w = profiler.calibrate_idle_floor(duration_s=2.5)
    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    env = _env_metadata(profiler, _model_revision(model_id, hf_config))
    max_model_len = ctx_len + long_tokens + 64
    llm = _build_llm(model_id, max_model_len, max_num_seqs)

    wp = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    for w in range(warmups):
        _ = llm.generate([{"prompt_token_ids": [100 + ((i * 3 + w) % 8000) for i in range(ctx_len)]}], wp, use_tqdm=False)
    torch.cuda.synchronize()

    def timed(prompts, n_tok):
        sp = SamplingParams(temperature=0.0, max_tokens=n_tok, min_tokens=n_tok, ignore_eos=True)
        torch.cuda.synchronize()
        profiler.start()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        raw = profiler.stop_raw()
        assert all(len(o.outputs[0].token_ids) == n_tok for o in outs), "unexpected output length"
        return raw

    dn = long_tokens - short_tokens
    records = []
    for B in batch_sizes:
        acc: dict[str, list[float]] = {k: [] for k in ("tps", "j", "w", "e2e_j", "t_long", "t_short")}
        for trial in range(num_trials):
            prompts = _synthetic_prompts(ctx_len, B, trial, "decode")
            # alternate order so slow drift (thermal, clocks) doesn't bias the difference
            if trial % 2 == 0:
                rs, rl = timed(prompts, short_tokens), timed(prompts, long_tokens)
            else:
                rl, rs = timed(prompts, long_tokens), timed(prompts, short_tokens)
            dt = max(rl["duration_s"] - rs["duration_s"], 1e-4)
            de = rl["total_joules"] - rs["total_joules"]
            acc["tps"].append(B * dn / dt)
            acc["j"].append(de / (B * dn))
            acc["w"].append(de / dt)
            acc["e2e_j"].append(rl["total_joules"] / (B * long_tokens))
            acc["t_long"].append(rl["duration_s"])
            acc["t_short"].append(rs["duration_s"])
        ms = {k: _mean_std(v, 4) for k, v in acc.items()}
        row = {
            "arch_label": arch_label, "model_id": model_id, "method": "decode_length_difference",
            "context_length": ctx_len, "batch_size": B, "short_tokens": short_tokens, "long_tokens": long_tokens,
            "num_trials": num_trials, "max_num_seqs": max_num_seqs, "max_model_len": max_model_len,
            "e1_max_concurrency": capacity, "over_capacity": B > math.floor(capacity),
            "decode_tok_per_s": ms["tps"][0], "decode_tok_per_s_std": ms["tps"][1],
            "per_seq_decode_tok_per_s": round(ms["tps"][0] / B, 3),
            "decode_joules_per_token": ms["j"][0], "decode_joules_per_token_std": ms["j"][1],
            "decode_mean_watts": ms["w"][0],
            "e2e_joules_per_gen_token": ms["e2e_j"][0], "e2e_joules_per_gen_token_std": ms["e2e_j"][1],
            "e2e_joules_per_request": round(ms["e2e_j"][0] * long_tokens, 3),
            "t_long_s": ms["t_long"][0], "t_short_s": ms["t_short"][0],
            "idle_watts": round(idle_w, 2), "environment": env,
        }
        records.append(row)
        print(f"  [{model_id.split('/')[1]} ctx={ctx_len} B={B:3d}] decode={ms['tps'][0]:8.1f}±{ms['tps'][1]:.1f} tok/s "
              f"J/tok={ms['j'][0]:.4f}±{ms['j'][1]:.4f} W={ms['w'][0]:.1f} e2e={ms['e2e_j'][0]:.3f} J/tok "
              f"over={row['over_capacity']}")

    profiler.shutdown()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    out = {"records": records}
    try:
        d = Path(f"{CACHE_DIR}/results/phase2")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"e2b_{tag}.json").write_text(json.dumps(out), encoding="utf-8")
        volume.commit()
    except Exception as e:
        print(f"[warn] volume save failed: {e}")
    return out


# ---------------------------------------------------------------------------
# E4: online FP8 (W8A8 per-tensor) -- uniform vs. Mamba mixer kept in BF16
# ---------------------------------------------------------------------------
FP8_VARIANTS: dict[str, dict[str, Any] | None] = {
    "bf16": None,
    "fp8": {"quantization": "fp8_per_tensor"},
    # First attempt; vLLM's Falcon-H1 has no "mamba" in its layer names, so this ignore
    # pattern matches nothing and the run is effectively a repeat of "fp8". Kept for provenance.
    "fp8_keep_mamba": {"quantization": "fp8_per_tensor",
                       "quantization_config": {"linear": "fp8_per_tensor", "ignore": ["*mamba*"]}},
    # Attention + MLP linears in FP8; Mamba-2 mixer linears (model.layers.{i}.mixer.in_proj /
    # out_proj in vLLM's falcon_h1.py) stay BF16.
    "fp8_keep_ssm": {"quantization": "fp8_per_tensor",
                     "quantization_config": {"linear": "fp8_per_tensor", "ignore": ["*.mixer.*"]}},
    # E4b: TII's official pre-quantized 4-bit checkpoints (all linears incl. Mamba; group 128).
    # The model id is per checkpoint, so these entries carry it; vLLM picks the kernel.
    "gptq_int4": {"model": "{base}-GPTQ-Int4"},
    "awq_int4": {"model": "{base}-AWQ"},
    # The H1 GPTQ checkpoint's config.json declares max_position_embeddings=8192 while the
    # base model declares 262144 (same rope_theta=1e11), so an 8K run (8192+192) is refused.
    # Restore the base model's value; nothing else in the config differs in a way that matters here.
    "gptq_int4_h1ctx": {"model": "{base}-GPTQ-Int4", "hf_overrides": {"max_position_embeddings": 262144}},
}


def _load_quality_corpus() -> list[str]:
    import ast

    src = Path("/root/phase1_benchmark_src.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EVAL_QUALITY_CORPUS":
            return ast.literal_eval(node.value)
    raise RuntimeError("EVAL_QUALITY_CORPUS not found")


@app.function(gpu="L4", cpu=4.0, memory=32768, volumes={CACHE_DIR: volume}, timeout=4 * 3600,
              single_use_containers=True)
def run_fp8(arch_label: str, model_id: str, variant: str, ctx_len: int, max_num_seqs: int,
            num_trials: int, tag: str, b_cap_limit: int = 64,
            short_tokens: int = 64, long_tokens: int = 128) -> dict[str, Any]:
    """One engine per (model, variant): weight footprint, KV/state capacity at ctx_len,
    quantized-layer census, perplexity on the Phase 1 24-passage corpus (vLLM
    prompt_logprobs, same tokenization), and decode-length-differenced throughput
    and J/token at B=1 and B=min(capacity, b_cap_limit)."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # in-process engine: logs + apply_model
    _LogCapture.KEYS = ("Maximum concurrency", "KV cache size", "Mamba cache blocks",
                        "Model loading took", "uantiz")
    cap = _LogCapture()
    import gc
    import math as _m
    import re
    import sys

    sys.path.insert(0, "/root")
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from vllm import SamplingParams
    from vllm_energy_mfu_profiler import VLLMEnergyMFUProfiler

    try:
        volume.reload()
    except Exception:
        pass
    row: dict[str, Any] = {"arch_label": arch_label, "model_id": model_id, "variant": variant,
                           "context_length": ctx_len, "max_num_seqs": max_num_seqs,
                           "quant_kwargs": FP8_VARIANTS[variant]}
    profiler = VLLMEnergyMFUProfiler(device_index=0, poll_interval_s=0.02)
    idle_w = profiler.calibrate_idle_floor(duration_s=2.5)
    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    row["environment"] = _env_metadata(profiler, _model_revision(model_id, hf_config))
    max_model_len = ctx_len + long_tokens + 64
    try:
        q = dict(FP8_VARIANTS[variant] or {})
        if "model" in q:
            q["model"] = q["model"].format(base=model_id)
            row["checkpoint"] = q["model"]
        llm = _build_llm(model_id, max_model_len, max_num_seqs, q)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:3000]
        m = re.search(r"available Mamba cache blocks \((\d+)\)", err)
        row.update({"status": "retry" if m else "init_failed", "error": err, "log_lines": cap.lines})
        if m:
            row["retry_max_num_seqs"] = int(m.group(1))
        return row

    # --- capacity + weights from the engine log ---
    for line in cap.lines:
        if (mm := re.search(r"[Mm]aximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)", line)):
            row["reported_max_concurrency"] = float(mm.group(2))
        if (mm := re.search(r"KV cache size:\s*([\d,]+)\s*tokens", line)):
            row["reported_kv_cache_tokens"] = int(mm.group(1).replace(",", ""))
        if (mm := re.search(r"Model loading took\s*([\d.]+)\s*Gi?B", line)):
            row["model_loading_gib"] = float(mm.group(1))
    row["log_lines"] = cap.lines[-40:]

    # --- census: parameter bytes by dtype, and whether any Mamba weight is FP8 ---
    def census(model):
        by_dtype: dict[str, int] = {}
        fp8_mamba, fp8_other, bf16_linear_mamba = 0, 0, 0
        for name, p in model.named_parameters():
            d = str(p.dtype).replace("torch.", "")
            by_dtype[d] = by_dtype.get(d, 0) + p.numel() * p.element_size()
            if "float8" in d:
                if "mamba" in name or "mixer" in name:
                    fp8_mamba += 1
                else:
                    fp8_other += 1
            elif ("mamba" in name) and name.endswith("proj.weight"):
                bf16_linear_mamba += 1
        return {"param_mib_by_dtype": {k: round(v / 2**20, 1) for k, v in by_dtype.items()},
                "fp8_params_in_mamba": fp8_mamba, "fp8_params_elsewhere": fp8_other,
                "bf16_mamba_proj_weights": bf16_linear_mamba}

    try:
        row["census"] = llm.apply_model(census)[0]
    except Exception as e:
        row["census"] = {"error": f"{type(e).__name__}: {e}"[:500]}

    # --- perplexity (Phase 1 recipe: truncation 1024, token-weighted mean NLL) ---
    # Base-model tokenizer for every variant, so PPL is scored on identical token ids.
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    ids = [tok(p, truncation=True, max_length=1024)["input_ids"] for p in _load_quality_corpus()]
    ids = [x for x in ids if len(x) >= 2]
    outs = llm.generate([{"prompt_token_ids": x} for x in ids],
                        SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0.0), use_tqdm=False)
    total_nll, total_n, passage_nlls = 0.0, 0, []
    for x, o in zip(ids, outs):
        lps = o.prompt_logprobs
        nll = -sum(lps[i][x[i]].logprob for i in range(1, len(x)))
        total_nll += nll
        total_n += len(x) - 1
        passage_nlls.append(nll / (len(x) - 1))
    row.update({"eval_tokens": total_n, "eval_ppl": round(_m.exp(total_nll / total_n), 4),
                "passage_nlls": [round(v, 5) for v in passage_nlls]})
    print(f"[fp8] {model_id} {variant}: ppl={row['eval_ppl']} cap={row.get('reported_max_concurrency')} "
          f"load={row.get('model_loading_gib')} GiB census={row['census']}")

    # --- decode-length differencing (same method as E2b) ---
    wp = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    for w in range(3):
        _ = llm.generate([{"prompt_token_ids": [100 + ((i * 3 + w) % 8000) for i in range(ctx_len)]}], wp,
                         use_tqdm=False)
    torch.cuda.synchronize()

    def timed(prompts, n_tok):
        sp = SamplingParams(temperature=0.0, max_tokens=n_tok, min_tokens=n_tok, ignore_eos=True)
        torch.cuda.synchronize()
        profiler.start()
        o = llm.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        raw = profiler.stop_raw()
        assert all(len(r.outputs[0].token_ids) == n_tok for r in o)
        return raw

    capf = row.get("reported_max_concurrency") or 1.0
    b_cap = max(1, min(int(_m.floor(capf)), max_num_seqs, b_cap_limit))
    dn = long_tokens - short_tokens
    points = []
    for B in sorted({1, b_cap}):
        acc: dict[str, list[float]] = {k: [] for k in ("tps", "j", "w", "e2e_j")}
        for trial in range(num_trials):
            prompts = _synthetic_prompts(ctx_len, B, trial, "decode")
            if trial % 2 == 0:
                rs, rl = timed(prompts, short_tokens), timed(prompts, long_tokens)
            else:
                rl, rs = timed(prompts, long_tokens), timed(prompts, short_tokens)
            dt = max(rl["duration_s"] - rs["duration_s"], 1e-4)
            de = rl["total_joules"] - rs["total_joules"]
            acc["tps"].append(B * dn / dt)
            acc["j"].append(de / (B * dn))
            acc["w"].append(de / dt)
            acc["e2e_j"].append(rl["total_joules"] / (B * long_tokens))
        ms = {k: _mean_std(v, 4) for k, v in acc.items()}
        points.append({"batch_size": B, "decode_tok_per_s": ms["tps"][0], "decode_tok_per_s_std": ms["tps"][1],
                       "decode_joules_per_token": ms["j"][0], "decode_joules_per_token_std": ms["j"][1],
                       "decode_mean_watts": ms["w"][0], "e2e_joules_per_gen_token": ms["e2e_j"][0],
                       "e2e_joules_per_gen_token_std": ms["e2e_j"][1]})
        print(f"  [{variant} B={B}] decode={ms['tps'][0]:.1f} tok/s J/tok={ms['j'][0]:.4f} e2e={ms['e2e_j'][0]:.3f}")
    row.update({"points": points, "num_trials": num_trials, "short_tokens": short_tokens,
                "long_tokens": long_tokens, "idle_watts": round(idle_w, 2), "status": "ok"})

    profiler.shutdown()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    try:
        d = Path(f"{CACHE_DIR}/results/phase2")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"e4_{tag}.json").write_text(json.dumps(row), encoding="utf-8")
        volume.commit()
    except Exception as e:
        print(f"[warn] volume save failed: {e}")
    return row


# ---------------------------------------------------------------------------
# E3b: summary quality. Generate natural summaries (chat template, stop at EOS),
# then score them with an independent judge model. Summaries are derived from
# FLORES+ text, so they stay on the private volume / results/private/ and only
# numeric scores are published.
# ---------------------------------------------------------------------------
SUMMARY_MAX_TOKENS = 384
JUDGE_MODEL = "Qwen/Qwen2.5-72B-Instruct-AWQ"


@app.function(gpu="L4", cpu=4.0, memory=32768, volumes={CACHE_DIR: volume}, timeout=2 * 3600,
              single_use_containers=True)
def run_summaries(arch_label: str, model_id: str, max_num_seqs: int = 32) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/root")
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from build_parallel_prompt_set import INSTRUCTION, load_documents

    try:
        volume.reload()
    except Exception:
        pass
    manifest = json.loads(Path("/root/parallel_manifest.json").read_text(encoding="utf-8"))
    docs = load_documents(manifest, cache_dir=HF_CACHE_DIR)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    prompts = []
    for d in docs:
        msgs = [{"role": "user", "content": d["text"] + INSTRUCTION[d["lang"]]}]
        # tokenize=False then encode: with tokenize=True, transformers 5.x returns a dict, not ids.
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        prompts.append({"prompt_token_ids": tok(text, add_special_tokens=False)["input_ids"]})
    max_len = max(len(p["prompt_token_ids"]) for p in prompts) + SUMMARY_MAX_TOKENS + 16
    llm = _build_llm(model_id, max_len, max_num_seqs)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=SUMMARY_MAX_TOKENS,
                                                repetition_penalty=1.05), use_tqdm=False)
    rows = []
    for d, o in zip(docs, outs):
        rows.append({"model_id": model_id, "group": d["group"], "doc_idx": d["doc_idx"], "lang": d["lang"],
                     "summary": o.outputs[0].text, "n_tokens": len(o.outputs[0].token_ids),
                     "finish_reason": o.outputs[0].finish_reason})
    out = {"records": rows, "max_tokens": SUMMARY_MAX_TOKENS, "decoding": "greedy, repetition_penalty=1.05, chat template"}
    d = Path(f"{CACHE_DIR}/results/private")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"summaries_{model_id.split('/')[-1]}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return out


JUDGE_PROMPT = """You are grading a summary of a document. The document and the summary are given below.
The summary was requested in {lang_name}.

Rate the summary on four criteria, each an integer from 1 (very poor) to 5 (excellent):
- faithfulness: every statement is supported by the document; no invented or wrong facts.
- coverage: the main points of the document are included.
- fluency: grammatical, natural {lang_name}; no repetition loops or broken text.
- language: 5 if the whole summary is in {lang_name}; 1 if it is mostly in another language.

Reply with only a JSON object, for example:
{{"faithfulness": 4, "coverage": 3, "fluency": 5, "language": 5}}

<document>
{document}
</document>

<summary>
{summary}
</summary>"""


@app.function(gpu="A100-80GB", cpu=8.0, memory=65536, volumes={CACHE_DIR: volume}, timeout=3 * 3600,
              single_use_containers=True)
def run_judge(summary_files: list[str]) -> dict[str, Any]:
    import re
    import sys

    sys.path.insert(0, "/root")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from build_parallel_prompt_set import load_documents

    volume.reload()
    manifest = json.loads(Path("/root/parallel_manifest.json").read_text(encoding="utf-8"))
    src = {(d["group"], d["doc_idx"], d["lang"]): d["text"] for d in load_documents(manifest, cache_dir=HF_CACHE_DIR)}
    items = []
    for f in summary_files:
        items += json.loads(Path(f"{CACHE_DIR}/results/private/{f}").read_text(encoding="utf-8"))["records"]
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL)
    names = {"ar": "Arabic", "en": "English"}
    prompts = []
    for it in items:
        content = JUDGE_PROMPT.format(lang_name=names[it["lang"]], document=src[(it["group"], it["doc_idx"], it["lang"])],
                                      summary=it["summary"].strip() or "(empty)")
        prompts.append(tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                               tokenize=False))
    max_len = max(len(tok(p)["input_ids"]) for p in prompts) + 128
    llm = LLM(model=JUDGE_MODEL, max_model_len=max_len, gpu_memory_utilization=0.92, max_num_seqs=32,
              enable_prefix_caching=True)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=64), use_tqdm=False)
    ar_re = re.compile("[؀-ۿ]")
    lat_re = re.compile("[A-Za-z]")
    scores = []
    for it, o in zip(items, outs):
        txt = o.outputs[0].text
        m = re.search(r"\{.*?\}", txt, re.S)
        try:
            sc = json.loads(m.group(0)) if m else {}
        except Exception:
            sc = {}
        s_text = it["summary"]
        n_ar, n_lat = len(ar_re.findall(s_text)), len(lat_re.findall(s_text))
        scores.append({k: it[k] for k in ("model_id", "group", "doc_idx", "lang", "n_tokens", "finish_reason")}
                      | {"judge": {k: sc.get(k) for k in ("faithfulness", "coverage", "fluency", "language")},
                         "judge_parse_ok": all(isinstance(sc.get(k), int) for k in ("faithfulness", "coverage", "fluency", "language")),
                         "arabic_script_share": round(n_ar / max(n_ar + n_lat, 1), 3),
                         "summary_chars": len(s_text)})
    out = {"judge_model": JUDGE_MODEL, "prompt": JUDGE_PROMPT, "scores": scores}
    d = Path(f"{CACHE_DIR}/results/phase2")
    (d / "e3b_summary_scores.json").write_text(json.dumps(out), encoding="utf-8")
    volume.commit()
    return out


# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(stage: str = "smoke", only: str = "", trials: int = 3):
    """--only filters the capacity stage, e.g. --only H1-7B:16384 (substring:ctx)."""
    out_dir = Path("results/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)

    if stage in ("latency-smoke", "latency-cal", "latency"):
        # E5: open-loop Poisson arrivals, 128 output tokens. --only = model substring.
        out_dir = Path("results/phase3")
        out_dir.mkdir(parents=True, exist_ok=True)
        models = [(l, m) for l, m, _w in SEVEN_B_TRIAD if not only or only in m]
        ctxs = (2048, 8192)
        n_req = {2048: 64, 8192: 40}
        reps = {2048: 3, 8192: 2}
        if stage == "latency-smoke":  # one short open-loop point at 0.5x the measured burst throughput
            jobs = [(l, m, 2048, [], [0.5], 16, 1, 16, 64, "") for l, m in models]
            name = "e5_latency_smoke.json"
        elif stage == "latency-cal":  # burst calibration only
            jobs = [(l, m, c, [], [], 1, 1, 32, 64, f"cal_{m.split('/')[-1]}_{c}") for l, m in models for c in ctxs]
            name = "e5_latency_cal.json"
        else:
            cal = json.loads((out_dir / "e5_latency_cal.json").read_text(encoding="utf-8"))
            f3 = {r["context_length"]: r["sat_req_per_s"] for r in cal["records"] if "Falcon3-7B" in r["model_id"]}
            jobs = []
            for l, m in models:
                for c in ctxs:  # common absolute rates per context, as fractions of Falcon3-7B's saturation
                    rates = [round(f3[c] * f, 4) for f in (0.5, 0.75, 0.9, 1.1, 1.3)]
                    jobs.append((l, m, c, rates, [], n_req[c], reps[c], 32, 64, f"{m.split('/')[-1]}_{c}"))
                    print(f"[latency] {m.split('/')[-1]} ctx={c} rates={rates}")
            name = "e5_latency.json"
        outs = list(run_latency.starmap(jobs, return_exceptions=True))
        records, failed = [], []
        for job, o in zip(jobs, outs):
            if isinstance(o, dict):
                records.append(o)
            else:
                failed.append({"model": job[1], "ctx": job[2], "error": str(o)[:2000]})
        path = out_dir / name
        path.write_text(json.dumps({"records": records, "failed": failed}, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {path} ({len(records)} jobs, {len(failed)} failed)")
        for r in records:
            print(f"  {r['model_id'].split('/')[1]:28s} ctx={r['context_length']:5d} burst sat {r['sat_req_per_s']:.3f} req/s")
        for f in failed:
            print(f"  FAILED {f['model']} ctx={f['ctx']}: {f['error'][:300]}")
        return

    if stage in ("mixed", "mixed-smoke"):
        # E3m: ar16k documents at 0/25/50/75/100% Arabic, every model (--only = model substring).
        out_dir = Path("results/phase3")
        out_dir.mkdir(parents=True, exist_ok=True)
        smoke = stage == "mixed-smoke"
        shares = [0.0, 0.5, 1.0] if smoke else [0.0, 0.25, 0.5, 0.75, 1.0]
        jobs = [(label, mid, "ar16k", shares, 1 if smoke else trials, 64, "" if smoke else mid.split("/")[-1])
                for label, mid, _w in SEVEN_B_TRIAD if not only or only in mid]
        outs = list(run_mixed_content.starmap(jobs, return_exceptions=True))
        records, failed = [], []
        for job, o in zip(jobs, outs):
            if isinstance(o, dict):
                records.extend(o["records"])
            else:
                failed.append({"model": job[1], "error": str(o)[:2000]})
        path = out_dir / ("e3m_smoke.json" if smoke else "e3m_mixed_content.json")
        path.write_text(json.dumps({"records": records, "failed": failed}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        print(f"\nSaved {path} ({len(records)} rows, {len(failed)} failed jobs)")
        for f in failed:
            print(f"  FAILED {f['model']}: {f['error'][:300]}")
        return

    if stage == "smoke":
        label, mid, w = SEVEN_B_TRIAD[2]
        # Phase 1 engine settings: max_num_seqs=8, max_model_len=8192+128+64
        out = run_batch_sweep.remote(label, mid, w, 2048, [1, 8], num_trials=2,
                                     max_num_seqs=8, max_model_len=8192 + DECODE_TOKENS + 64)
        path = out_dir / "e0_smoke.json"
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        ref = {"decode_tok_per_s": 16.42, "joules_per_token_total": 4.3898}
        for r in out["records"]:
            if r["batch_size"] == 1:
                d_tps = 100 * (r["agg_decode_tok_per_s"] / ref["decode_tok_per_s"] - 1)
                d_j = 100 * (r["joules_per_token_total"] / ref["joules_per_token_total"] - 1)
                print(f"\nB=1 vs Phase 1: tok/s {d_tps:+.1f}%  J/tok {d_j:+.1f}%  "
                      f"({'PASS' if abs(d_tps) <= 2 and abs(d_j) <= 2 else 'CHECK'}: target within 2%)")
        print(f"Saved {path}")

    elif stage == "capacity":
        args = []
        for label, mid, _w in SEVEN_B_TRIAD:
            for ctx in (2048, 8192, 16384):
                if only:
                    sub, _, c = only.partition(":")
                    if sub not in mid or (c and int(c) != ctx):
                        continue
                args.append((label, mid, ctx, 64))
        rows = list(run_capacity_probe.starmap(args, return_exceptions=True))
        # Retry Mamba-block-limited configs in fresh containers.
        for i, r in enumerate(rows):
            if isinstance(r, dict) and r.get("status") == "retry":
                n = r["retry_max_num_seqs"]
                print(f"[capacity] retrying {r['model_id']} ctx={r['context_length']} with max_num_seqs={n}")
                rr = run_capacity_probe.remote(r["arch_label"], r["model_id"], r["context_length"], n)
                rr["first_init_error"] = r["error"]
                rows[i] = rr
        clean = [r if isinstance(r, dict) else {"status": "exception", "error": str(r)[:2000]} for r in rows]
        path = out_dir / "e1_capacity.json"
        if only and path.exists():  # merge into the existing file
            old = json.loads(path.read_text(encoding="utf-8"))
            keys = {(r.get("model_id"), r.get("context_length")) for r in clean}
            clean = [r for r in old if (r.get("model_id"), r.get("context_length")) not in keys
                     and r.get("status") != "exception"] + clean
        path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
        print("\nmodel                         ctx    reported_conc  kv_tokens  max_num_seqs  status")
        for r in clean:
            print(f"{str(r.get('model_id','?')).split('/')[-1]:28s} {r.get('context_length','?'):>6} "
                  f"{str(r.get('reported_max_concurrency')):>14} {str(r.get('reported_kv_cache_tokens')):>10} "
                  f"{str(r.get('max_num_seqs')):>13}  {r.get('status')}")
        print(f"Saved {path}")

    elif stage == "sweep":
        cap_rows = json.loads((out_dir / "e1_capacity.json").read_text(encoding="utf-8"))
        caps = {(r["model_id"], r["context_length"]): r for r in cap_rows if r.get("status") == "ok"}
        jobs = []
        for label, mid, w in SEVEN_B_TRIAD:
            for ctx in (2048, 8192, 16384):
                if ctx == 16384 and "Mamba" in mid:
                    continue  # memory never binds for Mamba; 2K/8K suffice (PHASE2_PLAN.md)
                if only:
                    sub, _, c = only.partition(":")
                    if sub not in mid or (c and int(c) != ctx):
                        continue
                cr = caps[(mid, ctx)]
                mns = int(cr["max_num_seqs"])
                cap = float(cr["reported_max_concurrency"])
                fit = min(math.floor(cap), mns)
                bs = sorted({b for b in (1, 2, 4, 8, 16, 32, 64) if b < fit} | {fit})
                if fit < mns and 2 * fit <= mns:
                    bs.append(2 * fit)  # one over-capacity point to show saturation
                tag = f"{mid.split('/')[-1]}_{ctx}"
                jobs.append((label, mid, w, ctx, bs, 5, mns, None, 3, cap, tag))
                print(f"[sweep] {tag}: capacity={cap} max_num_seqs={mns} B={bs}")
        outs = list(run_batch_sweep.starmap(jobs, return_exceptions=True))
        records, traces, failed = [], [], []
        for job, o in zip(jobs, outs):
            if isinstance(o, dict):
                records.extend(o["records"])
                traces.extend(o["raw_traces"])
            else:
                failed.append({"tag": job[-1], "error": str(o)[:2000]})
        path = out_dir / ("e2_batching.json" if not only else f"e2_batching_{only.replace(':', '_')}.json")
        path.write_text(json.dumps({"records": records, "failed": failed}, indent=2), encoding="utf-8")
        (out_dir / path.name.replace(".json", "_traces.json")).write_text(json.dumps(traces), encoding="utf-8")
        print(f"\nSaved {path} ({len(records)} points, {len(failed)} failed jobs)")
        for f in failed:
            print(f"  FAILED {f['tag']}: {f['error'][:300]}")

    elif stage == "content":
        # E3: every model x document group, Arabic and English, all docs submitted at once.
        jobs = [(label, mid, group, 3, 64, f"{mid.split('/')[-1]}_{group}")
                for label, mid, _w in SEVEN_B_TRIAD for group in ("ar4k", "ar16k")]
        if only:
            jobs = [j for j in jobs if only.partition(":")[0] in j[1]
                    and (not only.partition(":")[2] or only.partition(":")[2] == j[2])]
        outs = list(run_content_matched.starmap(jobs, return_exceptions=True))
        records, failed = [], []
        for job, o in zip(jobs, outs):
            if isinstance(o, dict):
                records.extend(o["records"])
            else:
                failed.append({"tag": job[-1], "error": str(o)[:2000]})
        path = out_dir / "e3_content_matched.json"
        path.write_text(json.dumps({"records": records, "failed": failed}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        print(f"\nSaved {path} ({len(records)} rows, {len(failed)} failed jobs)")
        for f in failed:
            print(f"  FAILED {f['tag']}: {f['error'][:300]}")

    elif stage == "diff":
        # E2b: decode-length differencing for every within-capacity E2 point, plus
        # fit+1 (exact capacity check) for the attention models, and Mamba up to B=256.
        cap_rows = json.loads((out_dir / "e1_capacity.json").read_text(encoding="utf-8"))
        caps = {(r["model_id"], r["context_length"]): r for r in cap_rows if r.get("status") == "ok"}
        jobs = []
        for label, mid, _w in SEVEN_B_TRIAD:
            for ctx in (2048, 8192, 16384):
                if "Mamba" in mid:
                    if ctx == 16384:
                        continue
                    cap = 274.0 if ctx == 2048 else 267.0  # vLLM-reported at max_num_seqs=256 (mamba_ext run)
                    groups = [[1, 2, 4, 8, 16, 32, 64], [128, 256]] if ctx == 8192 else [[1, 2, 4, 8, 16, 32, 64, 128, 256]]
                    for gi, bs in enumerate(groups):
                        jobs.append((label, mid, ctx, bs, 3, 256, cap, f"{mid.split('/')[-1]}_{ctx}_g{gi}"))
                    continue
                cr = caps[(mid, ctx)]
                mns = int(cr["max_num_seqs"])
                cap = float(cr["reported_max_concurrency"])
                fit = min(math.floor(cap), mns)
                bs = sorted({b for b in (1, 2, 4, 8, 16, 32, 64) if b < fit} | {fit})
                if fit + 1 <= mns:
                    bs.append(fit + 1)
                jobs.append((label, mid, ctx, bs, 5, mns, cap, f"{mid.split('/')[-1]}_{ctx}"))
        if only:
            jobs = [j for j in jobs if only.partition(":")[0] in j[1]
                    and (not only.partition(":")[2] or int(only.partition(":")[2]) == j[2])]
        for j in jobs:
            print(f"[diff] {j[-1]}: B={j[3]} trials={j[4]} max_num_seqs={j[5]}")
        outs = list(run_decode_diff.starmap(jobs, return_exceptions=True))
        records, failed = [], []
        for job, o in zip(jobs, outs):
            if isinstance(o, dict):
                records.extend(o["records"])
            else:
                failed.append({"tag": job[-1], "error": str(o)[:2000]})
        path = out_dir / ("e2b_decode_diff.json" if not only else f"e2b_decode_diff_{only.replace(':', '_')}.json")
        path.write_text(json.dumps({"records": records, "failed": failed}, indent=2), encoding="utf-8")
        print(f"\nSaved {path} ({len(records)} points, {len(failed)} failed jobs)")
        for f in failed:
            print(f"  FAILED {f['tag']}: {f['error'][:300]}")

    elif stage == "followup":
        # E2b follow-ups: (a) Mamba 8K B=128 and B=256 split into separate containers
        # (the combined g1 job never returned); (b) headline points repeated in a fresh
        # container to check run-to-run (container/GPU) variance.
        cap_rows = json.loads((out_dir / "e1_capacity.json").read_text(encoding="utf-8"))
        caps = {(r["model_id"], r["context_length"]): r for r in cap_rows if r.get("status") == "ok"}
        triad = {mid.split("/")[-1]: (label, mid) for label, mid, _w in SEVEN_B_TRIAD}
        jobs = []
        lm, mm = triad["Falcon3-Mamba-7B-Instruct"]
        for b in (128, 256):
            jobs.append((lm, mm, 8192, [b], 3, 256, 267.0, f"Falcon3-Mamba-7B-Instruct_8192_b{b}"))
        for name, b in (("Falcon-H1-7B-Instruct", 10), ("Falcon3-7B-Instruct", 5)):
            label, mid = triad[name]
            cr = caps[(mid, 8192)]
            jobs.append((label, mid, 8192, [1, b], 5, int(cr["max_num_seqs"]),
                         float(cr["reported_max_concurrency"]), f"{name}_8192_repeat"))
        if only:
            jobs = [j for j in jobs if only in j[-1]]
        for j in jobs:
            print(f"[followup] {j[-1]}: B={j[3]} trials={j[4]} max_num_seqs={j[5]}")
        outs = list(run_decode_diff.starmap(jobs, return_exceptions=True))
        records, failed = [], []
        for job, o in zip(jobs, outs):
            if isinstance(o, dict):
                for r in o["records"]:
                    r["tag"] = job[-1]
                records.extend(o["records"])
            else:
                failed.append({"tag": job[-1], "error": str(o)[:2000]})
        path = out_dir / "e2b_followup.json"
        path.write_text(json.dumps({"records": records, "failed": failed}, indent=2), encoding="utf-8")
        print(f"\nSaved {path} ({len(records)} points, {len(failed)} failed jobs)")

    elif stage == "fp8":
        # E4: BF16 vs online FP8 per model at 8K; H1 also with its Mamba mixers kept BF16.
        # (Falcon3-Mamba has no non-Mamba linears to split, so it gets bf16/fp8 only.)
        plan = {"Falcon3-7B-Instruct": ("bf16", "fp8"),
                "Falcon-H1-7B-Instruct": ("bf16", "fp8", "fp8_keep_mamba", "fp8_keep_ssm"),
                "Falcon3-Mamba-7B-Instruct": ("bf16", "fp8")}
        jobs = []
        for label, mid, _w in SEVEN_B_TRIAD:
            name = mid.split("/")[-1]
            for v in plan[name]:
                jobs.append((label, mid, v, 8192, 256 if "Mamba" in name else 64, 3, f"{name}_{v}"))
        if only:
            jobs = [j for j in jobs if only in j[-1]]
        for j in jobs:
            print(f"[fp8] {j[-1]}: max_num_seqs={j[4]}")
        rows = list(run_fp8.starmap(jobs, return_exceptions=True))
        for i, r in enumerate(rows):
            if isinstance(r, dict) and r.get("status") == "retry":
                j = list(jobs[i])
                j[4] = r["retry_max_num_seqs"]
                print(f"[fp8] retrying {j[-1]} with max_num_seqs={j[4]}")
                rr = run_fp8.remote(*j)
                rr["first_init_error"] = r["error"]
                rows[i] = rr
        clean = [r if isinstance(r, dict) else {"tag": jobs[i][-1], "status": "exception", "error": str(r)[:2000]}
                 for i, r in enumerate(rows)]
        path = out_dir / ("e4_fp8.json" if not only else f"e4_fp8_{only}.json")
        path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
        print(f"\nSaved {path}")
        for r in clean:
            pts = "  ".join(f"B={p['batch_size']}: {p['decode_tok_per_s']:.1f} tok/s {p['decode_joules_per_token']:.3f} J"
                            for p in r.get("points", []))
            print(f"{str(r.get('model_id','?')).split('/')[-1]:28s} {r.get('variant', r.get('tag')):15s} "
                  f"{r.get('status')}  ppl={r.get('eval_ppl')} cap={r.get('reported_max_concurrency')} "
                  f"load={r.get('model_loading_gib')}  {pts}  {str(r.get('error',''))[:200]}")

    elif stage == "capsens":
        # Capacity sensitivity: E1 repeated at gpu_memory_utilization 0.90 and 0.94.
        mns = {(m, c): 58 if ("H1" in m and c == 16384) else 64 for _l, m, _w in SEVEN_B_TRIAD for c in (2048, 8192, 16384)}
        args = [(label, mid, ctx, mns[(mid, ctx)], util) for label, mid, _w in SEVEN_B_TRIAD
                if "Mamba" not in mid for ctx in (2048, 8192, 16384) for util in (0.90, 0.94)]
        rows = list(run_capacity_probe.starmap(args, return_exceptions=True))
        for i, r in enumerate(rows):
            if isinstance(r, dict) and r.get("status") == "retry":
                a = args[i]
                rr = run_capacity_probe.remote(a[0], a[1], a[2], r["retry_max_num_seqs"], a[4])
                rr["first_init_error"] = r["error"]
                rows[i] = rr
        clean = [r if isinstance(r, dict) else {"args": list(args[i]), "status": "exception", "error": str(r)[:2000]}
                 for i, r in enumerate(rows)]
        path = out_dir / "e1b_capacity_sensitivity.json"
        path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
        print(f"Saved {path}")
        for r in clean:
            print(f"{str(r.get('model_id', '?')).split('/')[-1]:24s} ctx={r.get('context_length')} "
                  f"util={r.get('gpu_memory_utilization')} conc={r.get('reported_max_concurrency')} {r.get('status')}")

    elif stage == "int4":
        # E4b: official TII 4-bit checkpoints at 8K, same protocol as E4 (PPL vs E4's BF16 engines).
        jobs = [("Pure Transformer (7B)", "tiiuae/Falcon3-7B-Instruct", "gptq_int4", 8192, 64, 3, "Falcon3-7B-Instruct_gptq_int4"),
                ("Pure Transformer (7B)", "tiiuae/Falcon3-7B-Instruct", "awq_int4", 8192, 64, 3, "Falcon3-7B-Instruct_awq_int4"),
                ("Parallel Hybrid (7B)", "tiiuae/Falcon-H1-7B-Instruct", "gptq_int4", 8192, 64, 3, "Falcon-H1-7B-Instruct_gptq_int4")]
        rows = list(run_fp8.starmap(jobs, return_exceptions=True))
        for i, r in enumerate(rows):
            if isinstance(r, dict) and r.get("status") == "retry":
                j = list(jobs[i])
                j[4] = r["retry_max_num_seqs"]
                rr = run_fp8.remote(*j)
                rr["first_init_error"] = r["error"]
                rows[i] = rr
        clean = [r if isinstance(r, dict) else {"tag": jobs[i][-1], "status": "exception", "error": str(r)[:2000]}
                 for i, r in enumerate(rows)]
        path = out_dir / "e4b_int4.json"
        path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
        print(f"Saved {path}")
        for r in clean:
            pts = "  ".join(f"B={p['batch_size']}: {p['decode_tok_per_s']:.1f} tok/s {p['decode_joules_per_token']:.3f} J"
                            for p in r.get("points", []))
            print(f"{r.get('checkpoint', r.get('tag'))} {r.get('status')} ppl={r.get('eval_ppl')} "
                  f"cap={r.get('reported_max_concurrency')} load={r.get('model_loading_gib')} {pts} {str(r.get('error', ''))[:300]}")

    elif stage == "int4h1":
        # Re-run only H1 GPTQ with the base model's max_position_embeddings; replace its row in e4b_int4.json.
        tag = "Falcon-H1-7B-Instruct_gptq_int4"
        r = run_fp8.remote("Parallel Hybrid (7B)", "tiiuae/Falcon-H1-7B-Instruct", "gptq_int4_h1ctx", 8192, 64, 3, tag)
        if r.get("status") == "retry":
            err = r["error"]
            r = run_fp8.remote("Parallel Hybrid (7B)", "tiiuae/Falcon-H1-7B-Instruct", "gptq_int4_h1ctx", 8192,
                               r["retry_max_num_seqs"], 3, tag)
            r["first_init_error"] = err
        path = out_dir / "e4b_int4.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        for x in rows:  # keep the refused first attempt for provenance, marked as superseded
            if x.get("checkpoint", "").endswith("Falcon-H1-7B-Instruct-GPTQ-Int4") and x.get("status") == "init_failed":
                x["superseded_by"] = "gptq_int4_h1ctx"
        rows = [x for x in rows if x.get("variant") != "gptq_int4_h1ctx"] + [r]
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        pts = "  ".join(f"B={p['batch_size']}: {p['decode_tok_per_s']:.1f} tok/s {p['decode_joules_per_token']:.3f} J"
                        for p in r.get("points", []))
        print(f"Saved {path}\n{r.get('checkpoint')} {r.get('status')} ppl={r.get('eval_ppl')} "
              f"cap={r.get('reported_max_concurrency')} load={r.get('model_loading_gib')} {pts} {str(r.get('error', ''))[:300]}")

    elif stage == "summaries":
        # E3b step 1: natural summaries of every E3 document (private; not published).
        outs = list(run_summaries.starmap([(l, m) for l, m, _w in SEVEN_B_TRIAD], return_exceptions=True))
        priv = Path("results/private")
        priv.mkdir(parents=True, exist_ok=True)
        for (_l, m, _w), o in zip(SEVEN_B_TRIAD, outs):
            if isinstance(o, dict):
                (priv / f"summaries_{m.split('/')[-1]}.json").write_text(json.dumps(o, ensure_ascii=False, indent=1),
                                                                         encoding="utf-8")
                fr = [r["finish_reason"] for r in o["records"]]
                print(f"{m}: {len(fr)} summaries, stopped={fr.count('stop')} length={fr.count('length')}")
            else:
                print(f"FAILED {m}: {str(o)[:500]}")

    elif stage == "judge":
        # E3b step 2: score all summaries with an independent judge model (scores only are saved publicly).
        files = [f"summaries_{m.split('/')[-1]}.json" for _l, m, _w in SEVEN_B_TRIAD]
        out = run_judge.remote(files)
        path = out_dir / "e3b_summary_scores.json"
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved {path} ({len(out['scores'])} scores)")

    elif stage == "mamba_ext":
        # E2 extension: Falcon3-Mamba-7B was still scaling at B=64 (max_num_seqs=64).
        # Re-run on an engine with max_num_seqs=256 (E1: 302-308 Mamba blocks at 2K/8K).
        # B=64 is repeated to check consistency across the two engine configs.
        # n=3 trials (prefill of 256 x 8K sequences dominates cost).
        label, mid, w = SEVEN_B_TRIAD[1]
        caps = {r["context_length"]: r for r in json.loads((out_dir / "e1_capacity.json").read_text(encoding="utf-8"))
                if r.get("model_id") == mid}
        jobs = [(label, mid, w, ctx, [64, 128, 256], 3, 256, None, 3,
                 float(caps[ctx]["reported_max_concurrency"]), f"mamba_ext_{ctx}") for ctx in (2048, 8192)]
        outs = list(run_batch_sweep.starmap(jobs, return_exceptions=True))
        records, traces, failed = [], [], []
        for job, o in zip(jobs, outs):
            if isinstance(o, dict):
                records.extend(o["records"])
                traces.extend(o["raw_traces"])
            else:
                failed.append({"tag": job[-1], "error": str(o)[:2000]})
        path = out_dir / "e2_mamba_ext.json"
        path.write_text(json.dumps({"records": records, "failed": failed}, indent=2), encoding="utf-8")
        (out_dir / "e2_mamba_ext_traces.json").write_text(json.dumps(traces), encoding="utf-8")
        print(f"\nSaved {path} ({len(records)} points, {len(failed)} failed jobs)")
        for f in failed:
            print(f"  FAILED {f['tag']}: {f['error'][:300]}")

    elif stage == "mamba_long":
        # Review fix: with max_num_batched_tokens = max_model_len, vLLM prefills about one
        # prompt per step, so at B > short_tokens the early requests finish their short run
        # before the last prompt is prefilled and the (long - short) difference is no longer
        # all full-batch decode. Re-measure Mamba B=128/256 with short_tokens >= B.
        label, mid, _w = SEVEN_B_TRIAD[1]
        jobs = []
        for ctx in (2048, 8192):
            cap = 274.0 if ctx == 2048 else 267.0
            for b in (128, 256):
                jobs.append((label, mid, ctx, [b], 3, 256, cap, f"mamba_long_{ctx}_b{b}", 320, 448))
        if only:
            jobs = [j for j in jobs if only in j[7]]
        for j in jobs:
            print(f"[mamba_long] {j[7]}: B={j[3]} short={j[8]} long={j[9]}")
        outs = list(run_decode_diff.starmap(jobs, return_exceptions=True))
        records, failed = [], []
        for job, o in zip(jobs, outs):
            if isinstance(o, dict):
                for r in o["records"]:
                    r["tag"] = job[7]
                records.extend(o["records"])
            else:
                failed.append({"tag": job[7], "error": str(o)[:2000]})
        # With --only, write one file per job so separate (parallel) launches don't collide;
        # merge them into e2c_mamba_long_decode.json afterwards.
        path = out_dir / ("e2c_mamba_long_decode.json" if not only else f"e2c_mamba_long_decode_{only}.json")
        path.write_text(json.dumps({"records": records, "failed": failed}, indent=2), encoding="utf-8")
        print(f"\nSaved {path} ({len(records)} points, {len(failed)} failed jobs)")

    else:
        raise SystemExit(f"unknown stage '{stage}'")
