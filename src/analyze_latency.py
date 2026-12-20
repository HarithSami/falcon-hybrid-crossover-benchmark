"""E5 analysis: tail latency and energy under open-loop Poisson arrivals.

Reads results/phase3/e5_latency.json (written by `modal_vllm_batching.py --stage latency`),
pools the requests of all repeats at each arrival rate, and prints p50/p95 TTFT, p95 TPOT, p50/p95
end-to-end latency and energy per generated token over the run window (idle gaps included).
Writes results/phase3/e5_latency_summary.json and results/plots/phase3_latency.{png,pdf}.

Usage: python src/analyze_latency.py
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "phase3" / "e5_latency.json"
MODELS = [  # same palette as plot_phase2.py
    ("tiiuae/Falcon3-7B-Instruct", "Falcon3-7B (Transformer)", "#1f77b4", "o"),
    ("tiiuae/Falcon-H1-7B-Instruct", "Falcon-H1-7B (Hybrid)", "#d62728", "^"),
    ("tiiuae/Falcon3-Mamba-7B-Instruct", "Falcon3-Mamba-7B (SSM)", "#2ca02c", "s"),
]


def pct(vals: list[float], p: float) -> float:
    v = sorted(vals)
    return v[min(len(v) - 1, math.ceil(p * len(v)) - 1)]


def summarize(data: dict) -> list[dict]:
    rows = []
    for rec in data["records"]:
        by: dict[float, list[dict]] = {}
        for run in rec["runs"]:
            by.setdefault(run["rate_req_s"], []).append(run)
        for rate, runs in sorted(by.items()):
            reqs = [q for r in runs for q in r["requests"]]
            ttft = [q["ttft_s"] for q in reqs]
            tpot = [q["tpot_s"] for q in reqs]
            e2e = [q["e2e_s"] for q in reqs]
            rows.append({
                "model_id": rec["model_id"], "context_length": rec["context_length"],
                "rate_req_s": rate, "load_vs_own_burst": round(rate / rec["sat_req_per_s"], 2),
                "burst_sat_req_s": round(rec["sat_req_per_s"], 3), "n_requests": len(reqs),
                "ttft_p50_s": pct(ttft, 0.5), "ttft_p95_s": pct(ttft, 0.95),
                "tpot_p95_ms": round(1000 * pct(tpot, 0.95)),
                "e2e_p50_s": pct(e2e, 0.5), "e2e_p95_s": pct(e2e, 0.95),
                "j_per_token_window": round(sum(r["j_per_token_window"] for r in runs) / len(runs), 3),
            })
    return rows


def plot(rows: list[dict], out: Path) -> None:
    metrics = [("ttft_p95_s", "TTFT p95 (s)"), ("tpot_p95_ms", "TPOT p95 (ms)"),
               ("j_per_token_window", "Energy per token over window (J)")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex="row")
    for i, ctx in enumerate((2048, 8192)):
        for j, (key, ylabel) in enumerate(metrics):
            ax = axes[i][j]
            for mid, label, color, marker in MODELS:
                pts = sorted((r["rate_req_s"], r[key]) for r in rows
                             if r["model_id"] == mid and r["context_length"] == ctx)
                ax.plot(*zip(*pts), color=color, marker=marker, label=label)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            if i == 1:
                ax.set_xlabel("Arrival rate (req/s)")
            if j == 0:
                ax.set_title(f"{'2K' if ctx == 2048 else '8K'} input, 128 output", loc="left", fontsize=10)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out}.pdf", bbox_inches="tight")


def main() -> None:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    rows = summarize(data)
    (SRC.parent / "e5_latency_summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    plot(rows, ROOT / "results" / "plots" / "phase3_latency")
    for ctx in (2048, 8192):
        print(f"\n=== {ctx} input tokens, 128 output (n={rows[0]['n_requests']} requests per point at 2K, pooled repeats)")
        print(f"{'model':16s} {'rate':>6s} {'load':>5s} {'TTFT p50':>9s} {'TTFT p95':>9s} {'TPOT p95':>9s} "
              f"{'E2E p50':>8s} {'E2E p95':>8s} {'J/tok':>6s}")
        for mid, label, _, _ in MODELS:
            for r in (r for r in rows if r["model_id"] == mid and r["context_length"] == ctx):
                print(f"{label.split(' ')[0]:16s} {r['rate_req_s']:6.3f} {r['load_vs_own_burst']:5.2f} "
                      f"{r['ttft_p50_s']:9.2f} {r['ttft_p95_s']:9.2f} {r['tpot_p95_ms']:8d}ms "
                      f"{r['e2e_p50_s']:8.1f} {r['e2e_p95_s']:8.1f} {r['j_per_token_window']:6.3f}")


if __name__ == "__main__":
    main()
