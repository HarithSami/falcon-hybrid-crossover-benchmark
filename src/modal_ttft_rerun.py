"""Re-run Falcon-H1-7B HF-eager BF16 at N=512 and N=4096 (Phase 1 Table 1 TODO).

Phase 1 had a large TTFT std at these two contexts (258.2 +/- 175.4 ms at 512),
attributed to a first-trial allocator/kernel warmup spike. This re-runs the
identical Phase 1 function (src/modal_benchmark.py::run_gpu_benchmark, same
image, n=5) for H1 only, and writes to a separate file so the published
results/benchmark_crossover.json is never overwritten.

Usage: modal run src/modal_ttft_rerun.py::ttft_rerun
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from modal_benchmark import app, run_gpu_benchmark  # noqa: E402


@app.local_entrypoint()
def ttft_rerun():
    out = run_gpu_benchmark.remote("Parallel Hybrid (7B)", "tiiuae/Falcon-H1-7B-Instruct", "bf16", [512, 4096], 128, 5)
    path = Path("results/phase2/h1_ttft_rerun.json")
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {path}")
