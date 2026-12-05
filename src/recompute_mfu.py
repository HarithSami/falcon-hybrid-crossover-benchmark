"""Recompute stored MFU after the attention-FLOPs fix (query heads, not KV heads).

Before the fix, VLLMEnergyMFUProfiler.compute_report counted attention-score
FLOPs as 4 * L * H_kv * d * s. GQA shares K/V across query heads but not the
QK^T / AV work, so the correct count is 4 * L * H_q * d * s. This rewrites
mfu_pct / achieved_tflops in the vLLM result files from each row's own decode
throughput, and checks that the OLD formula reproduces the stored value first.
(The hf_roofline section is rebuilt by src/recompute_hf_roofline.py.)

Usage: python src/recompute_mfu.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from recompute_hf_roofline import PEAK_BF16_TFLOPS, PROFILES  # noqa: E402

FILES = [
    ("results/benchmark_vllm_mfu.json", "vllm_cudagraph"),
    ("results/phase2/e0_smoke.json", "records"),
    ("results/phase2/e2_batching.json", "records"),
    ("results/phase2/e2_mamba_ext.json", "records"),
]


def _flops_per_tok(prof, avg_seq: int, heads: int) -> float:
    return 2.0 * prof.num_params + 4.0 * prof.num_layers * heads * prof.head_dim * avg_seq


def recompute(row: dict) -> tuple[float, float]:
    prof = PROFILES[row["model_id"]]
    tps = row.get("agg_decode_tok_per_s", row.get("decode_tok_per_s"))
    avg_seq = row["context_length"] + row.get("decode_tokens", 127) // 2
    old = _flops_per_tok(prof, avg_seq, prof.num_kv_heads) * tps / 1e12 / PEAK_BF16_TFLOPS * 100
    new_tflops = _flops_per_tok(prof, avg_seq, prof.num_q_heads) * tps / 1e12
    return old, new_tflops


def main() -> None:
    for path, key in FILES:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = [r for r in data[key] if "mfu_pct" in r]
        worst = 0.0
        for r in rows:
            old, tflops = recompute(r)
            # H1 used 4 KV heads in the old hf_roofline profile but 2 (config) in-container;
            # the check is loose because stored values are rounded to 0.01.
            r.setdefault("mfu_pct_pre_fix", r["mfu_pct"])  # idempotent on re-runs
            worst = max(worst, abs(old - r["mfu_pct_pre_fix"]))
            r["mfu_pct"] = round(tflops / PEAK_BF16_TFLOPS * 100, 3)
            r["achieved_tflops"] = round(tflops, 3)
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{path}: {len(rows)} rows, max |old formula - stored| = {worst:.3f} MFU points")


if __name__ == "__main__":
    main()
