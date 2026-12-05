"""Phase 2b follow-up analysis: one numeric summary from the follow-up result files.

Inputs (results/phase2/): e1_capacity.json, e1b_capacity_sensitivity.json, e4_fp8.json,
e4b_int4.json, h1_ttft_rerun.json, e3b_summary_scores.json. Also results/benchmark_crossover.json
for the Phase 1 TTFT reference. Output: results/phase2/phase2b_summary.json (numbers only; no
FLORES+ text and no generated summaries).
"""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

P2 = Path("results/phase2")
SHORT = {"tiiuae/Falcon3-7B-Instruct": "Falcon3-7B", "tiiuae/Falcon-H1-7B-Instruct": "Falcon-H1-7B",
         "tiiuae/Falcon3-Mamba-7B-Instruct": "Falcon3-Mamba-7B"}


def load(name):
    return json.loads((P2 / name).read_text(encoding="utf-8"))


def rows(obj):
    return obj if isinstance(obj, list) else obj.get("records", [])


def capacity_sensitivity():
    pts = defaultdict(dict)  # (ctx) -> {(model, util): conc}
    for r in rows(load("e1_capacity.json")) + rows(load("e1b_capacity_sensitivity.json")):
        if r.get("status", "ok") != "ok" or r.get("model_id") not in SHORT:
            continue
        pts[r["context_length"]][(SHORT[r["model_id"]], r["gpu_memory_utilization"])] = r["reported_max_concurrency"]
    out = []
    for ctx in sorted(pts):
        for util in (0.90, 0.92, 0.94):
            f3, h1 = pts[ctx].get(("Falcon3-7B", util)), pts[ctx].get(("Falcon-H1-7B", util))
            if f3 and h1:
                out.append({"context_length": ctx, "gpu_memory_utilization": util, "falcon3_capacity": f3,
                            "h1_capacity": h1, "h1_over_falcon3": round(h1 / f3, 3)})
    return out


def precision_table():
    out = []
    for r in load("e4_fp8.json") + load("e4_fp8_fp8_keep_ssm.json") + load("e4b_int4.json"):
        if not isinstance(r, dict) or r.get("context_length") != 8192:
            continue
        row = {"model": SHORT.get(r["model_id"]), "variant": r["variant"],
               "checkpoint": r.get("checkpoint", r["model_id"]), "status": r.get("status")}
        if r.get("status") == "ok":
            pts = sorted(r.get("points", []), key=lambda p: p["batch_size"])
            row |= {"weights_gib": r.get("model_loading_gib"), "capacity": r.get("reported_max_concurrency"),
                    "ppl": r.get("eval_ppl"),
                    "b1_tok_per_s": pts[0]["decode_tok_per_s"], "b1_decode_j": pts[0]["decode_joules_per_token"],
                    "b_cap": pts[-1]["batch_size"], "bcap_tok_per_s": pts[-1]["decode_tok_per_s"],
                    "bcap_decode_j": pts[-1]["decode_joules_per_token"],
                    "bcap_e2e_j": pts[-1].get("e2e_joules_per_gen_token")}
        else:
            row["error"] = str(r.get("error", ""))[:300]
            row["superseded_by"] = r.get("superseded_by")
        out.append(row)
    bf16_ppl = {x["model"]: x["ppl"] for x in out if x["variant"] == "bf16" and x["status"] == "ok"}
    for x in out:
        if x["status"] == "ok" and x["model"] in bf16_ppl:
            x["ppl_delta_pct_vs_vllm_bf16"] = round(100 * (x["ppl"] / bf16_ppl[x["model"]] - 1), 2)
    return out


def ttft():
    p1 = {r["context_length"]: r for r in json.loads(Path("results/benchmark_crossover.json").read_text(encoding="utf-8"))
          if "H1" in r.get("model_id", "") and r.get("precision", "bf16") == "bf16"}
    out = []
    for r in load("h1_ttft_rerun.json")["records"]:
        t = r["ttft_ms_trials"]
        warm = t[1:]
        out.append({"context_length": r["context_length"], "trials_ms": t,
                    "mean_all_ms": r["ttft_ms"], "std_all_ms": r["ttft_std_ms"],
                    "mean_excl_first_ms": round(st.mean(warm), 2), "std_excl_first_ms": round(st.stdev(warm), 2),
                    "phase1_mean_ms": p1.get(r["context_length"], {}).get("ttft_ms"),
                    "phase1_std_ms": p1.get(r["context_length"], {}).get("ttft_std_ms"),
                    "note": "decode/energy from this host not used (slower eager SSM host, 6.9 vs ~9 tok/s)"})
    return out


def summaries():
    d = load("e3b_summary_scores.json")
    keys = ("faithfulness", "coverage", "fluency", "language")
    g = defaultdict(list)
    for x in d["scores"]:
        g[(SHORT[x["model_id"]], x["lang"], x["group"])].append(x)
        g[(SHORT[x["model_id"]], x["lang"], "all")].append(x)
    out = []
    for (m, lang, grp), v in sorted(g.items()):
        ok = [x for x in v if x["judge_parse_ok"]]
        row = {"model": m, "lang": lang, "group": grp, "n": len(v), "n_parsed": len(ok)}
        for k in keys:
            vals = [x["judge"][k] for x in ok]
            row[k] = round(st.mean(vals), 2)
            row[k + "_se"] = round(st.stdev(vals) / len(vals) ** 0.5, 2)
        row["truncated_share"] = round(sum(x["finish_reason"] == "length" for x in v) / len(v), 3)
        row["arabic_script_share_mean"] = round(st.mean(x["arabic_script_share"] for x in v), 3)
        if lang == "ar":
            row["n_below_0.8_arabic_script"] = sum(x["arabic_script_share"] < 0.8 for x in v)
        out.append(row)
    return {"judge_model": d["judge_model"], "summary_max_tokens": 384, "decoding": "greedy, repetition_penalty=1.05",
            "rows": out}


if __name__ == "__main__":
    res = {"capacity_sensitivity": capacity_sensitivity(), "precision_8k": precision_table(),
           "h1_ttft_rerun": ttft(), "summary_quality": summaries()}
    path = P2 / "phase2b_summary.json"
    path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {path}")
    for r in res["precision_8k"]:
        print(r)
    for r in res["h1_ttft_rerun"]:
        print(r)
    for r in res["summary_quality"]["rows"]:
        if r["group"] == "all":
            print(r)
