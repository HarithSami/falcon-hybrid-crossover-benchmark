"""Phase 2 plots: batched vLLM serving on one NVIDIA L4 (E1 capacity + E2 sweep).

Reads results/phase2/e1_capacity.json and results/phase2/e2_batching.json and
writes results/plots/phase2_batching_charts.{png,pdf}. Colors and markers match
src/plot_results.py (architecture palette).

Usage: python src/plot_phase2.py
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
P2 = ROOT / "results" / "phase2"
OUT = ROOT / "results" / "plots" / "phase2_batching_charts"

MODELS = [  # (model_id, short label, color, marker) -- same palette as plot_results.py
    ("tiiuae/Falcon3-7B-Instruct", "Falcon3-7B (Transformer)", "#1f77b4", "o"),
    ("tiiuae/Falcon-H1-7B-Instruct", "Falcon-H1-7B (Hybrid)", "#d62728", "^"),
    ("tiiuae/Falcon3-Mamba-7B-Instruct", "Falcon3-Mamba-7B (SSM)", "#2ca02c", "s"),
]
CTX_STYLE = {2048: ("-", "2K"), 8192: ("--", "8K"), 16384: ("-.", "16K")}  # ":" is reserved for over-capacity connectors


def save(fig, out, extras):
    """PNG for the README keeps the title and footnote; the paper's PDF drops them (the caption has them)."""
    fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
    for a in extras:
        a.set_visible(False)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    print(f"Saved {out}.png / .pdf")


def load():
    cap = json.loads((P2 / "e1_capacity.json").read_text(encoding="utf-8"))
    # E2b (decode by 128-vs-64-token differencing) supersedes E2's prefill-subtraction numbers.
    e2 = json.loads((P2 / "e2b_decode_diff.json").read_text(encoding="utf-8"))["records"]
    fu = P2 / "e2b_followup.json"  # Mamba 8K B=128/256 (separate jobs); repeats are not re-plotted
    if fu.exists():
        e2 += [r for r in json.loads(fu.read_text(encoding="utf-8"))["records"] if "Mamba" in r["model_id"]]
    # Mamba B>64 with 64-vs-128 differencing is invalid (one prefill per step lets early requests
    # decode during later prompts' prefill). Replace those points with the 320-vs-448 re-run.
    ml = P2 / "e2c_mamba_long_decode.json"
    if ml.exists():
        # End-to-end J/token must come from the 128-token run like every other point: the
        # 448-token E2c run spreads the same prefill over 3.5x more tokens.
        e2e_128 = {(r["context_length"], r["batch_size"]): r["e2e_joules_per_gen_token"]
                   for r in e2 if "Mamba" in r["model_id"] and r["batch_size"] > 64}
        e2 = [r for r in e2 if not ("Mamba" in r["model_id"] and r["batch_size"] > 64)]
        for r in json.loads(ml.read_text(encoding="utf-8"))["records"]:
            r = dict(r, e2e_joules_per_gen_token=e2e_128[(r["context_length"], r["batch_size"])])
            e2.append(r)
    else:
        e2 = [r for r in e2 if not ("Mamba" in r["model_id"] and r["batch_size"] > 64)]
    return cap, e2


def apply_style():
    """Same look as the Phase 1 figures (src/plot_results.py): default sans font, bold panel titles."""
    plt.rcParams.update({
        "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.2, "figure.titlesize": 12.0,
        "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def kfmt(y):
    return f"{y / 1000:.1f}k" if y >= 1000 else f"{y:,.0f}"


def series(e2, mid, ctx):
    rows = sorted((r for r in e2 if r["model_id"] == mid and r["context_length"] == ctx),
                  key=lambda r: r["batch_size"])
    return rows


def main():
    cap, e2 = load()
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.6))
    ax_tps, ax_j, ax_cap, ax_best = axes.ravel()

    # (a) aggregate throughput and (b) J/token vs batch size
    for mid, label, color, marker in MODELS:
        for ctx, (ls, _) in CTX_STYLE.items():
            rows = series(e2, mid, ctx)
            if not rows:
                continue
            for ax, key, skey in ((ax_tps, "decode_tok_per_s", "decode_tok_per_s_std"),
                                  (ax_j, "decode_joules_per_token", "decode_joules_per_token_std")):
                fit = [r for r in rows if not r["over_capacity"]]
                over = [r for r in rows if r["over_capacity"]]
                ax.errorbar([r["batch_size"] for r in fit], [r[key] for r in fit],
                            yerr=[r[skey] for r in fit], color=color, ls=ls, marker=marker,
                            ms=5, lw=1.6, capsize=2)
                if over:  # dotted connector + hollow marker: requests beyond capacity queue
                    last = fit[-1]
                    ax.plot([last["batch_size"], over[0]["batch_size"]], [last[key], over[0][key]],
                            color=color, ls=":", lw=1.0, alpha=0.7)
                    ax.plot([r["batch_size"] for r in over], [r[key] for r in over], ls="",
                            marker=marker, ms=7, mfc="white", mec=color, mew=1.5)
    for ax in (ax_tps, ax_j):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256"])
        ax.set_xlabel("Batch size B (hollow: one over capacity)")
    ax_tps.set_yscale("log")
    ax_tps.set_ylabel("Aggregate decode throughput (tok/s)\n(prefill excluded)")
    ax_tps.set_title("(a) Throughput vs. batch size")
    ax_j.set_yscale("log")
    ax_j.set_ylabel("Decode-only J per generated token\n(total board; prefill excluded)")
    ax_j.set_title("(b) Decode energy per token vs. batch size")

    # (c) E1 capacity
    ctxs = [2048, 8192, 16384]
    width = 0.26
    for i, (mid, label, color, _) in enumerate(MODELS):
        vals = []
        for ctx in ctxs:
            r = next((r for r in cap if r.get("model_id") == mid and r.get("context_length") == ctx), None)
            vals.append(r.get("reported_max_concurrency") if r else None)
        xs = [j + (i - 1) * width for j in range(len(ctxs))]
        ax_cap.bar(xs, [v or 0 for v in vals], width=width, color=color, alpha=0.85)
        for x, v in zip(xs, vals):
            if v:
                ax_cap.text(x, v * 1.08, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
    ax_cap.set_yscale("log")
    ax_cap.set_ylim(1, 900)
    ax_cap.set_xticks(range(len(ctxs)))
    ax_cap.set_xticklabels(["2K", "8K", "16K"])
    ax_cap.set_xlabel("Context length per sequence")
    ax_cap.set_ylabel("Max concurrent sequences (vLLM-reported)")
    ax_cap.set_title("(c) Sequences that fit on one L4 (24 GB)")

    # (d) best efficiency at each model's capacity
    for i, (mid, label, color, _) in enumerate(MODELS):
        xs, ys, hatch = [], [], []
        for j, ctx in enumerate(ctxs):
            rows = [r for r in series(e2, mid, ctx) if not r["over_capacity"]]
            if not rows:
                continue
            best = min(rows, key=lambda r: r["decode_joules_per_token"])
            xs.append(j + (i - 1) * width)
            ys.append(best["decode_joules_per_token"])
            hatch.append("")
            # end-to-end: hardware energy of the 128-token run (prefill included) / generated tokens
            e2e = best["e2e_joules_per_gen_token"]
            ax_best.plot(xs[-1], e2e, marker="D", ms=6, color="black", zorder=5)
            ax_best.text(xs[-1] + 0.03, e2e * 1.12, f"{e2e:.2f}", ha="left", va="bottom", fontsize=7.4, fontweight="bold")
            ax_best.text(xs[-1], ys[-1] * 1.08, f"{ys[-1]:.2f}\nB={best['batch_size']}",
                         ha="center", va="bottom", fontsize=7.4)
        for x, y, h in zip(xs, ys, hatch):
            ax_best.bar(x, y, width=width, color=color, alpha=0.85, hatch=h, edgecolor="white" if not h else "#1a5e1a")
    ax_best.set_yscale("log")
    ax_best.set_ylim(0.025, 12)
    ax_best.set_xticks(range(len(ctxs)))
    ax_best.set_xticklabels(["2K", "8K", "16K"])
    ax_best.set_xlabel("Context length per sequence")
    ax_best.set_ylabel("J per generated token at best B")
    ax_best.set_title("(d) Bars: decode-only.  diamonds: end-to-end (incl. prefill)")

    handles = [Line2D([], [], color=c, marker=m, ls="-", label=l) for _, l, c, m in MODELS]
    handles += [Line2D([], [], color="#333333", ls=ls, label=f"{name} context") for ls, name in CTX_STYLE.values()]
    handles += [Line2D([], [], color="#333333", marker="o", ls="", mfc="white", label="Over capacity (queued)"),
                Line2D([], [], color="black", marker="D", ls="", label="End-to-end J/token (incl. prefill)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.045))
    st = fig.suptitle("Phase 2: batched vLLM serving on one NVIDIA L4 (BF16, vLLM 0.32.0; decode = 128- minus 64-token runs, Mamba B>64: 448 minus 320; n=5, Mamba n=3)",
                 fontsize=11.5)
    ft = fig.text(0.5, -0.075, "Synthetic prompts, all requests submitted at once, greedy, ignore_eos. Energy from the NVML hardware counter; board power is ~72 W (TDP cap) at every B, so J/token ≈ 72 W / throughput.\n"
             "Falcon3-Mamba-7B: prefill ~1.4–1.5x slower than Falcon3-7B, and 50% vs. 90% (H1) on the 200-item quality suite. Falcon3-7B at 2K actually fits 23 (vLLM reports 22.4).",
             ha="center", va="top", fontsize=8.3, color="#444444")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save(fig, OUT, [st, ft])


def plot_e3():
    """E3: same FLORES+ documents in Arabic and English, all submitted at once."""
    path = P2 / "e3_content_matched.json"
    if not path.exists():
        return
    rows = json.loads(path.read_text(encoding="utf-8"))["records"]
    groups = [("ar4k", "20 docs x ~4K Arabic chars"), ("ar16k", "12 docs x ~16K Arabic chars")]
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0))
    width = 0.26
    metrics = [
        ("e2e_j_per_doc", "Energy per document (J)\n(prefill + 128-token summary)", "(a) Energy per document"),
        ("docs_per_hour", "Documents per hour (one L4)", "(b) Throughput"),
        ("prompt_tokens_total", "Prompt tokens for the same content", "(c) Tokens needed"),
    ]
    for ax, (key, ylabel, title) in zip(axes, metrics):
        cats = [(g, lang) for g, _ in groups for lang in ("en", "ar")]
        for i, (mid, label, color, _) in enumerate(MODELS):
            xs, ys = [], []
            for j, (g, lang) in enumerate(cats):
                r = next((r for r in rows if r["model_id"] == mid and r["group"] == g and r["lang"] == lang), None)
                if r is None:
                    continue
                y = r[key] / r["n_docs"] if key == "prompt_tokens_total" else r[key]
                xs.append(j + (i - 1) * width)
                ys.append(y)
                if not (key == "prompt_tokens_total" and lang == "en"):
                    ax.text(xs[-1], y * 1.02, kfmt(y), ha="center", va="bottom", fontsize=7.5)
            ax.bar(xs, ys, width=width, color=color, alpha=0.85, label=label)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([f"{'English' if l == 'en' else 'Arabic'}\n{g.replace('ar', '~')}" for g, l in cats])
        ax.set_ylabel(ylabel if key != "prompt_tokens_total" else "Prompt tokens per document")
        ax.set_title(title)
        ax.set_ylim(0, max(p.get_height() for p in ax.patches) * 1.3)
    axes[0].legend(loc="upper left", fontsize=8)
    st = fig.suptitle("E3: identical content in English and Arabic (FLORES+ parallel sentences), "
                 "all documents submitted at once, vLLM 0.32.0 on one NVIDIA L4, n=3", fontsize=11)
    ft = fig.text(0.5, -0.04, "~4K / ~16K = Arabic characters per document; the English documents carry the same sentences. "
             "Energy from the NVML hardware counter. Summaries are greedy, ignore_eos, 128 tokens.",
             ha="center", va="top", fontsize=8.3, color="#444444")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, OUT.parent / "phase2_e3_arabic_english", [st, ft])


def plot_e4():
    """E4: online FP8 at 8K (capacity, decode J/token, end-to-end J/token, dPPL) + eager profiler."""
    paths = [P2 / "e4_fp8.json", P2 / "e4_fp8_fp8_keep_ssm.json"]
    if not all(p.exists() for p in paths):
        return
    rows = [r for p in paths for r in json.loads(p.read_text(encoding="utf-8"))
            if r.get("status") == "ok" and r.get("variant") != "fp8_keep_mamba"]  # keep_mamba matched nothing (= fp8)
    bf16 = {r["model_id"]: r for r in rows if r["variant"] == "bf16"}
    cfgs = [  # (model_id, variant, label, color, hatch)
        ("tiiuae/Falcon3-7B-Instruct", "bf16", "Falcon3 BF16", "#1f77b4", ""),
        ("tiiuae/Falcon3-7B-Instruct", "fp8", "Falcon3 FP8", "#1f77b4", "//"),
        ("tiiuae/Falcon-H1-7B-Instruct", "bf16", "H1 BF16", "#d62728", ""),
        ("tiiuae/Falcon-H1-7B-Instruct", "fp8", "H1 FP8 (all)", "#d62728", "//"),
        ("tiiuae/Falcon-H1-7B-Instruct", "fp8_keep_ssm", "H1 FP8, SSM BF16", "#d62728", ".."),
        ("tiiuae/Falcon3-Mamba-7B-Instruct", "bf16", "Mamba BF16*", "#2ca02c", ""),
    ]
    get = {(r["model_id"], r["variant"]): r for r in rows}

    def cap_pt(r):
        return max(r["points"], key=lambda p: p["batch_size"])

    metrics = [
        ("Weights loaded (GiB)", lambda r: r["model_loading_gib"], "(a) Weight memory", "{:.2f}"),
        ("vLLM max concurrency at 8K", lambda r: r["reported_max_concurrency"], "(b) Capacity at 8K", "{:.1f}"),
        ("Decode J/token at B = capacity", lambda r: cap_pt(r)["decode_joules_per_token"], "(c) Decode energy", "{:.3f}"),
        ("End-to-end J per generated token", lambda r: cap_pt(r)["e2e_joules_per_gen_token"],
         "(d) End-to-end energy (8K in, 128 out)", "{:.2f}"),
        ("PPL change vs. BF16 (%)", lambda r: 100 * (r["eval_ppl"] / bf16[r["model_id"]]["eval_ppl"] - 1),
         "(e) Perplexity drift (24 passages)", "{:+.2f}"),
    ]
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.6))
    axes = axes.ravel()
    for ax, (ylabel, fn, title, fmt) in zip(axes, metrics):
        for i, (mid, v, label, color, hatch) in enumerate(cfgs):
            r = get.get((mid, v))
            if r is None:
                continue
            y = fn(r)
            ax.bar(i, y, color=color, alpha=0.85 if not hatch else 0.55, hatch=hatch, edgecolor="black", linewidth=0.5)
            ax.text(i, y, fmt.format(y), ha="center", va="bottom" if y >= 0 else "top", fontsize=9)
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels([c[2] for c in cfgs], rotation=40, ha="right", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title, fontsize=11.5)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0) * 1.25, hi * 1.15)
    axes[1].set_yscale("log")
    axes[1].set_ylim(1, 600)
    # (f) eager profiler control
    ax = axes[5]
    prof = P2 / "e4_eager_profiler_analysis.json"
    if prof.exists():
        pr = json.loads(prof.read_text(encoding="utf-8"))
        names = {"Falcon3-7B-Instruct": ("Falcon3", "#1f77b4"), "Falcon-H1-7B-Instruct": ("H1", "#d62728"),
                 "Falcon3-Mamba-7B-Instruct": ("Mamba", "#2ca02c")}
        order = ["Falcon3-7B-Instruct", "Falcon-H1-7B-Instruct", "Falcon3-Mamba-7B-Instruct"]
        for i, m in enumerate(order):
            r = next(x for x in pr if x["model"] == m)
            busy, tpot = r["gpu_busy_ms_per_step"], r["unprofiled_tpot_ms"]
            ax.bar(i, busy, color=names[m][1], alpha=0.85, edgecolor="black", linewidth=0.5)
            ax.bar(i, max(tpot - busy, 0), bottom=busy, color="white", edgecolor=names[m][1], hatch="xx", linewidth=0.8)
            ax.text(i, tpot, f"{tpot:.0f} ms\n{100 * r['gpu_idle_share_vs_unprofiled_tpot']:.0f}% idle\n"
                    f"{r['kernels_per_step']:,.0f} kernels", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels([names[m][0] for m in order], fontsize=10)
        ax.set_ylim(0, 265)
        ax.set_ylabel("ms per decoded token (HF eager, 2K, B=1)", fontsize=10.5)
        ax.set_title("(f) Eager decode: GPU busy vs. idle", fontsize=11.5)
        ax.legend(handles=[Patch(facecolor="#999999", label="GPU kernels running"),
                           Patch(facecolor="white", edgecolor="#555555", hatch="xx", label="GPU idle (host dispatch)")],
                  fontsize=8.5, loc="upper left")
    st = fig.suptitle("E4: online FP8 (W8A8 per-tensor) in vLLM 0.32.0 at 8K context, and an HF-eager profiler control, "
                 "one NVIDIA L4", fontsize=11)
    ft = fig.text(0.5, -0.02, "*vLLM's online FP8 quantizes 0 layers of Falcon3-Mamba-7B, so its FP8 run is identical to BF16 "
             "(not shown). (c)/(d) at B = min(floor(capacity), 64); n=3. (e) PPL via vLLM prompt_logprobs; BF16 matches "
             "Phase 1 HF PPL within 0.5%. (f) torch.profiler trace, 32 decode steps; unprofiled per-token time.",
             ha="center", va="top", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, OUT.parent / "phase2_e4_fp8_profiler", [st, ft])


def plot_pareto():
    """Throughput vs. per-sequence latency (TPOT) from the E2b decode-differencing points.
    TPOT = 1000 / per-sequence decode tok/s, i.e. the time between output tokens each
    user sees once decoding is under way (prefill / time-to-first-token excluded)."""
    _cap, e2 = load()
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=False)
    for ax, ctx in zip(axes, (2048, 8192, 16384)):
        for mid, label, color, marker in MODELS:
            rows = [r for r in series(e2, mid, ctx) if not r.get("over_capacity")]
            if not rows:
                continue
            x = [1000.0 / r["per_seq_decode_tok_per_s"] for r in rows]
            y = [r["decode_tok_per_s"] for r in rows]
            ax.plot(x, y, marker=marker, color=color, label=label, lw=1.6, ms=5)
            for xi, yi, r in zip(x, y, rows):
                if r["batch_size"] == max(rr["batch_size"] for rr in rows) or r["batch_size"] == 64:
                    ax.annotate(f"B={r['batch_size']}", (xi, yi), textcoords="offset points",
                                xytext=(-30, 5) if "Falcon3-7B" in mid else (4, -10), fontsize=8.5, color=color)
        for slo in (100, 200):
            ax.axvline(slo, color="#888888", ls=":", lw=0.9)
            ax.text(slo, 0.02, f" {slo} ms", fontsize=8.5, color="#666666", va="bottom",
                    transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_xlim(50, 230)
        ax.set_xticks([60, 80, 100, 150, 200])
        ax.set_xticklabels(["60", "80", "100", "150", "200"])
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if str(int(v))[0] in "25" else ""))
        ax.set_xlabel("Time per output token (ms)")
        ax.set_title(f"{CTX_STYLE[ctx][1]} context")
    axes[0].set_ylabel("Decode throughput (tok/s)")
    axes[2].legend(*axes[0].get_legend_handles_labels(), fontsize=8.5, loc="lower right")
    st = fig.suptitle("Throughput vs. steady-state time per token, within capacity (vLLM 0.32.0, one L4, BF16; "
                 "decode by length differencing)", fontsize=11)
    ft = fig.text(0.5, -0.03, "Up-and-left is better. Dotted lines: example 100 / 200 ms TPOT targets. "
             "Each point is one batch size B <= capacity; stalls while other requests prefill, and queueing, are not included.",
             ha="center", va="top", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, OUT.parent / "phase2_throughput_vs_tpot", [st, ft])


if __name__ == "__main__":
    main()
    plot_e3()
    plot_e4()
    plot_pareto()
