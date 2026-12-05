"""Analyze the E4 eager torch.profiler traces (results/phase2/traces/e4_trace_*.json.gz).

The in-container summary in e4_eager_profiler.json is wrong: the "fwd_step"
record_function also appears on the GPU timeline as a gpu_user_annotation that
spans each whole step, so it was counted as a kernel and GPU "busy" came out
equal to wall time. This recomputes, over the decode steps only (CPU fwd_step
ranges 2..N; range 1 is prefill):

  * GPU busy ms/step  = union of real device activity (cat kernel / gpu_memcpy /
                        gpu_memset), annotations excluded;
  * wall ms/step      = first decode fwd_step start -> last device event end;
  * idle share        = 1 - busy / wall (profiled run);
  * kernels/step, mean kernel duration, and CPU launch-API calls/step;
  * busy vs. the UNprofiled TPOT, since the profiler itself slows the host.

Usage: python src/analyze_eager_traces.py
"""
import gzip
import json
from pathlib import Path

MODELS = ["Falcon3-7B-Instruct", "Falcon3-Mamba-7B-Instruct", "Falcon-H1-7B-Instruct"]
DEVICE_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
LAUNCH = {"cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cudaMemcpyAsync", "cudaMemsetAsync"}


def union_us(iv):
    tot, cs, ce = 0.0, None, None
    for s, e in sorted(iv):
        if ce is None or s > ce:
            if ce is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + ((ce - cs) if ce is not None else 0.0)


def analyze(model: str, summary: dict) -> dict:
    path = Path(f"results/phase2/traces/e4_trace_{model}.json.gz")
    evs = json.loads(gzip.open(path, "rt", encoding="utf-8").read())["traceEvents"]
    x = [e for e in evs if e.get("ph") == "X" and "dur" in e]
    steps = sorted((e for e in x if e.get("name") == "fwd_step" and e.get("cat") == "user_annotation"),
                   key=lambda e: e["ts"])
    dev = [e for e in x if e.get("cat") in DEVICE_CATS]
    t0 = steps[1]["ts"]
    d = [e for e in dev if e["ts"] >= t0]
    t_end = max(e["ts"] + e["dur"] for e in d)
    n = len(steps) - 1
    busy = union_us([(e["ts"], e["ts"] + e["dur"]) for e in d]) / 1000.0
    wall = (t_end - t0) / 1000.0
    kern = [e for e in d if e["cat"] == "kernel"]
    launches = sum(1 for e in x if e.get("cat") == "cuda_runtime" and e.get("name") in LAUNCH and e["ts"] >= t0)
    tpot = summary["unprofiled_tpot_ms"]
    busy_step = busy / n
    return {
        "model": model, "decode_steps": n,
        "unprofiled_tpot_ms": tpot,
        "profiled_wall_ms_per_step": round(wall / n, 2),
        "gpu_busy_ms_per_step": round(busy_step, 2),
        "gpu_idle_share_profiled": round(1 - busy / wall, 3),
        "gpu_idle_share_vs_unprofiled_tpot": round(max(0.0, 1 - busy_step / tpot), 3),
        "kernels_per_step": round(len(kern) / n, 1),
        "mean_kernel_us": round(sum(e["dur"] for e in kern) / max(len(kern), 1), 1),
        "median_kernel_us": round(sorted(e["dur"] for e in kern)[len(kern) // 2], 1),
        "launch_api_calls_per_step": round(launches / n, 1),
        "host_us_per_launch_unprofiled": round(1000.0 * tpot / max(launches / n, 1), 1),
    }


def main():
    summ = {r["model_id"].split("/")[-1]: r for r in json.loads(
        Path("results/phase2/e4_eager_profiler.json").read_text(encoding="utf-8")) if "model_id" in r}
    rows = [analyze(m, summ[m]) for m in MODELS]
    out = Path("results/phase2/e4_eager_profiler_analysis.json")
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        print(r)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
