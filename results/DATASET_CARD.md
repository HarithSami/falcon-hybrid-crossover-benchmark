---
annotations_creators:
- machine-generated
language_creators:
- machine-generated
language:
- en
- ar
license: apache-2.0
pretty_name: "Falcon 7B Triad Architecture Crossover, Quantization Ablation & vLLM Energy Telemetry Dataset"
tags:
- energy-efficiency
- green-ai
- llm-telemetry
- vllm
- mamba
- ssm
- hybrid-architecture
- falcon-h1
- falcon3
- quantization
- roofline
- modal
size_categories:
- 10K<n<100K
---

# Falcon 7B Triad Telemetry Dataset: Architecture Crossover, Branch-Aware Quantization & vLLM Energy

## Dataset Summary

This dataset contains empirical hardware telemetry, latency, energy consumption, and fidelity metrics collected across the **Technology Innovation Institute (TII) 7B architectural triad**:
1. **Pure Transformer (GQA):** [`tiiuae/Falcon3-7B-Instruct`](https://huggingface.co/tiiuae/Falcon3-7B-Instruct) (28 layers)
2. **Pure State-Space Model (SSM / Mamba-1):** [`tiiuae/Falcon3-Mamba-7B-Instruct`](https://huggingface.co/tiiuae/Falcon3-Mamba-7B-Instruct) (64 mixer layers)
3. **Parallel Hybrid (Mamba-2 + Attention):** [`tiiuae/Falcon-H1-7B-Instruct`](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct) (44 parallel hybrid layers)

All measurements were captured on isolated **NVIDIA L4 GPUs (24 GB GDDR6, 300 GB/s peak memory bandwidth, 72 W TDP)** via Modal serverless infrastructure with 50 Hz NVML board power polling and hardware cumulative energy counter integration.

This is the **v2 re-run dataset**, superseding earlier preliminary 2-trial runs with $n=5$ independent trials per configuration, full error bounds (mean $\pm$ sample std / standard error), a 24-passage bilingual corpus ($2,179\text{--}4,511$ scored tokens), and a 200-unique-item zero-shot benchmark across 4 domains.

**Phase 2 (2026-12-05)** adds batched `vLLM` 0.32.0 serving on the same L4 under `results/phase2/`: per-model concurrent-sequence capacity at 2K/8K/16K, batch-size sweeps with decode measured by length differencing, identical FLORES+ content in Arabic and English (energy per document; no FLORES+ text is included), online FP8 with and without the Mamba mixer kept in BF16, and HF-eager `torch.profiler` decode traces. **Phase 2b (2026-12-06)** adds capacity sensitivity to the memory budget, TII's official 4-bit checkpoints, an H1 TTFT re-run with per-trial values, and LLM-judge scores for summaries of the E3 documents (scores only: the generated summaries are derived from FLORES+ and are not included). Summary in `results/RESULTS.md` §3b.

---

## File Inventory & Descriptions

The `results/` directory contains structured JSON benchmarks, raw high-frequency power traces, and publication-ready plots:

| File | Description | Records / Format |
| :--- | :--- | :--- |
| `results/RESULTS.md` | Human-readable single source of truth containing consolidated tables, supported claims, and withdrawn v1 claims. | Markdown report |
| `results/benchmark_crossover.json` | 7B 3-architecture BF16 context sweep (512 to 16,384 tokens) in Hugging Face eager mode ($n=5$ trials). | JSON list (15 objects) |
| `results/benchmark_quant-ablation.json` | 7B quantization ablation comparing `bf16`, `int4_uniform` (NF4 across all linear layers), and `int4_mixed_ssm` (NF4 on Attention/MLP, native BF16 on Mamba SSM layers) at contexts 512, 2048, and 8192 ($n=5$ trials). | JSON list (24 objects) |
| `results/benchmark_vllm_mfu.json` | Engine comparison between Hugging Face eager execution and `vLLM` v1 with CUDA Graphs across contexts 512, 2048, and 8192 ($n=5$ trials), reporting throughput, energy, and analytical GDDR6 MBU/MFU. | JSON object with keys `hf_roofline` and `vllm_cudagraph` |
| `results/benchmark_smoke.json` | Initial verification run on smaller 1B/1.5B models (`Falcon3-1B-Instruct` and `Falcon-H1-1.5B-Deep-Instruct`) evaluating fused CUDA kernels vs reference PyTorch fallbacks. | JSON list (5 objects) |
| `results/raw_50hz_crossover_traces.json` | 50 Hz (20 ms interval) time-series power telemetry logs for all crossover benchmark configurations. | JSON list (15 trace objects) |
| `results/raw_50hz_quant-ablation_traces.json` | 50 Hz time-series power telemetry logs for all quantization ablation configurations. | JSON list (24 trace objects) |
| `results/raw_50hz_vllm_traces.json` | 50 Hz time-series power telemetry logs for all vLLM CUDA graph runs. | JSON list (9 trace objects) |
| `results/phase2/e1_capacity.json` | Phase 2 E1: vLLM-reported max concurrent sequences per model at 2K / 8K / 16K (vLLM 0.32.0). | JSON list |
| `results/phase2/e2_batching.json` (+ `_traces`) | Phase 2 E2: batch-size sweep (prefill-subtraction decode; superseded for decode by E2b) with 50 Hz traces. | JSON object `records` / `failed` |
| `results/phase2/e2b_decode_diff.json`, `e2b_followup.json` | Phase 2 E2b: decode by 128-vs-64-token length differencing, capacity+1 points, Mamba up to B=256, and repeats in a second container. Because vLLM prefills about one prompt per step here, differencing isolates full-batch decode only while B ≤ 64: the Mamba B=128/256 decode values in these files are methodologically invalid, though within 4% of the E2c re-measurement (end-to-end values are fine). | JSON object `records` / `failed` |
| `results/phase2/e2c_mamba_long_decode.json` | Phase 2 E2c: Falcon3-Mamba-7B at B=128/256 (2K, 8K) re-measured with 448-vs-320-token differencing, which replaces the invalid E2b values. | JSON object `records` / `failed` |
| `results/phase2/e2_mamba_ext.json` (+ `_traces`) | Superseded: earlier Mamba B=64–256 run with prefill subtraction. Kept for the record. | JSON object `records` / `failed` |
| `results/phase2/e3_content_matched.json` | Phase 2 E3: identical FLORES+ content in Arabic and English; energy per document, documents/hour, prompt tokens. Contains no FLORES+ text. | JSON object `records` |
| `results/phase2/e4_fp8.json`, `e4_fp8_fp8_keep_ssm.json` | Phase 2 E4: online FP8 vs BF16 at 8K (weights, capacity, dtype census, perplexity, decode/end-to-end energy). | JSON list |
| `results/phase2/e4_eager_profiler_analysis.json` (+ `traces/`) | Phase 2 E4: HF-eager `torch.profiler` decode traces (GPU busy vs idle, kernels per token). `e4_eager_profiler.json` is superseded: its in-container busy fraction (0.99) and idle (0.0) fields are wrong; use the analysis file. | JSON list; gzipped Chrome traces |
| `results/phase2/e1b_capacity_sensitivity.json` | Phase 2b: E1 capacity probe repeated at `gpu_memory_utilization` 0.90 and 0.94 (Falcon3-7B, H1). | JSON list |
| `results/phase2/e4b_int4.json` | Phase 2b: TII's official GPTQ-Int4 / AWQ checkpoints at 8K (same protocol as E4). The two H1 GPTQ rows record why that checkpoint could not be served. | JSON list |
| `results/phase2/h1_ttft_rerun.json`, `h1_ttft_rerun_run1.json` | Phase 2b: Falcon-H1-7B HF-eager TTFT at 512 / 4096 re-run with the Phase 1 function; the first file includes per-trial TTFT (`ttft_ms_trials`); `_run1` is a superseded first attempt without per-trial values. Decode/energy fields come from a slower host and are not used. | JSON object `records` |
| `results/phase2/e3b_summary_scores.json` | Phase 2b: LLM-judge (Qwen2.5-72B-Instruct-AWQ) scores 1–5 for faithfulness, coverage, fluency and language of each model's summary of each E3 document, plus finish reason and Arabic-script share. Contains no text. | JSON object `scores` |
| `results/phase2/phase2b_summary.json` | Phase 2b: aggregated numbers from the files above (`src/analyze_phase2b.py`). | JSON object |
| `data/parallel_prompts/manifest.json` | FLORES+ sentence IDs and token counts used to rebuild E3 documents (text is not redistributed). | JSON |
| `results/plots/` | Publication-ready 2x2 multi-panel plots generated from the benchmark JSONs in both high-res PNG (300 DPI) and vector PDF formats. | PNG and PDF files |

### Plot Files in `results/plots/`
- `benchmark_crossover_charts.png` / `.pdf`: 2x2 grid displaying (a) Decode throughput vs context length in HF eager, (b) Persistent state vs peak prefill $\Delta$VRAM, (c) Total decode energy per token, and (d) Prefill TTFT.
- `benchmark_quant-ablation_charts.png` / `.pdf`: 2x2 grid displaying (a) Within-model $\Delta$PPL% vs static weight footprint, (b) Token-level logit $\text{KL}(P_{\text{bf16}} \parallel Q)$, (c) 200-item zero-shot probe accuracy, and (d) Total decode energy per token at 8K context.
- `benchmark_vllm_mfu_charts.png` / `.pdf`: 2x2 grid displaying (a) Decode throughput (vLLM CUDA graphs vs HF eager), (b) GDDR6 Model Bandwidth Utilization (MBU %), (c) Total decode energy per token, and (d) Prefill TTFT.
- `benchmark_smoke_charts.png`: Initial 1B / 1.5B sanity check summary.
- `phase2_batching_charts.png` / `.pdf`: Phase 2 (a) decode throughput and (b) decode J/token vs batch size, (c) capacity, (d) decode-only vs end-to-end J/token.
- `phase2_e3_arabic_english.png` / `.pdf`: Arabic vs English on identical content: energy per document, documents per hour, prompt tokens.
- `phase2_e4_fp8_profiler.png` / `.pdf`: FP8 weights, capacity, energy, PPL drift; HF-eager GPU busy vs idle per token.
- `phase2_throughput_vs_tpot.png` / `.pdf`: aggregate decode throughput vs steady-state time per output token (after all prompts are prefilled; prefill stalls not included), within capacity, per context.

---

## Schema & Field Definitions

### `benchmark_crossover.json` & `benchmark_quant-ablation.json`
Each entry in the list contains the following attributes:

- `timestamp` *(str)*: ISO-8601 execution timestamp.
- `arch_label` *(str)*: Architecture descriptor (`Pure Transformer (7B)`, `Pure SSM / Mamba (7B)`, `Parallel Hybrid (7B)`).
- `model_id` *(str)*: Hugging Face repository identifier.
- `model_revision` *(str)*: Exact git commit hash of the model snapshot.
- `precision` *(str)*: Precision configuration (`bf16`, `int4_uniform`, or `int4_mixed_ssm`).
- `gpu_name` *(str)*: Accelerator model name (`NVIDIA L4`).
- `memory_type` *(str)*: GPU DRAM technology (`GDDR6`).
- `num_trials` *(int)*: Repetitions measured per condition ($n=5$).
- `idle_watts` *(float)*: Pre-load baseline idle board power (W) before loading weights or allocating CUDA context.
- `post_load_idle_watts` *(float)*: Post-load idle board power (W) with resident weights and CUDA runtime initialized.
- `weights_vram_mb` *(float)*: Static model weight memory footprint in MiB.
- `context_length` *(int)*: Prompt sequence length in tokens (512, 2048, 4096, 8192, 16384).
- `decode_tokens` *(int)*: Autoregressive token budget (128 generated; 127 measured decode steps).
- `ttft_ms` *(float)*: Prefill Time-To-First-Token in milliseconds (mean across $n=5$ trials).
- `ttft_std_ms` *(float)*: Sample standard deviation of TTFT across trials.
- `decode_tok_per_s` *(float)*: Steady-state autoregressive decode throughput in tokens per second (mean).
- `decode_tok_per_s_std` *(float)*: Sample standard deviation of decode throughput.
- `tpot_ms` *(float)*: Time-Per-Output-Token in milliseconds ($1000 / \text{decode\_tok\_per\_s}$).
- `tpot_std_ms` *(float)*: Sample standard deviation of TPOT.
- `peak_vram_mb` *(float)*: `torch.cuda.max_memory_allocated()` in MiB during generation (includes static weights, prefill workspace, and persistent state).
- `kv_or_state_growth_mb` *(float)*: Peak VRAM minus static weights in MiB.
- `analytical_persistent_state_mb` *(float)*: Exact theoretical persistent state footprint (KV cache + SSM conv1d/recurrent state) computed from architecture configuration parameters.
- `analytical_total_decode_vram_mb` *(float)*: Static weights plus analytical persistent state in MiB.
- `mean_watts` *(float)*: Mean board power draw during active decode phase (W).
- `mean_watts_std` *(float)*: Sample standard deviation of mean board power.
- `peak_watts` *(float)*: Peak instantaneous board power observed during decode (W).
- `joules_per_token_total` *(float)*: Total energy consumed per decode token ($E_{\text{total}} = (E_{\text{decode}} - E_{\text{prefill}}) / N_{\text{tokens}}$), integrated from NVML cumulative energy counters. **Primary energy metric.**
- `joules_per_token_total_std` *(float)*: Sample standard deviation of total J/tok.
- `joules_per_token_dynamic` *(float)*: Marginal dynamic energy per token after subtracting pre-load idle power. Reported as secondary metric due to container-to-container idle variance.
- `joules_per_token_dynamic_std` *(float)*: Sample standard deviation of dynamic J/tok.
- `eval_tokens_count` *(int)*: Number of scored tokens on the bilingual evaluation corpus.
- `eval_ppl` *(float)*: Exponentiated cross-entropy loss on the evaluation corpus.
- `ppl_delta_pct` *(float)*: Relative percentage perplexity difference relative to the model's own BF16 baseline: $(\text{PPL}_Q - \text{PPL}_{\text{bf16}}) / \text{PPL}_{\text{bf16}} \times 100\%$.
- `ppl_delta_se_pct` *(float)*: Passage-level standard error for $\Delta$PPL% ($n=24$ passages).
- `kl_div_vs_bf16` *(float)*: Mean token-level forward Kullback-Leibler divergence $\text{KL}(P_{\text{bf16}} \parallel Q)$ over next-token logits (nats).
- `kl_div_se` *(float)*: Token-level standard error of the KL divergence.
- `top1_agree_pct` *(float)*: Percentage of greedy argmax tokens identical between quantized and BF16 predictions.
- `eval_tasks_n` *(int)*: Total items in deterministic evaluation benchmark ($N=200$ unique items).
- `task_accuracy_pct` *(float)*: Overall accuracy percentage on the 200-unique-item benchmark.
- `task_accuracy_se_pct` *(float)*: Binomial standard error of benchmark accuracy ($\sqrt{p(1-p)/N} \times 100\%$).
- `domain_accuracy_pct` *(dict)*: Accuracy breakdown across 4 domains (`math`, `systems`, `arabic`, `recall`).
- `environment` *(dict)*: Runtime library versions, driver, and CUDA details.
- `status` *(str)*: Execution status (`ok`).

### `benchmark_vllm_mfu.json`
Contains two top-level keys:
- `hf_roofline`: Analytical GDDR6 Roofline MBU and MFU derived from the HF eager crossover benchmark via `src/recompute_hf_roofline.py`.
- `vllm_cudagraph`: Direct measurements from `vLLM` v1 with CUDA graph capture across contexts 512, 2048, and 8192 ($n=5$ trials).

Key engine-specific fields include:
- `engine` *(str)*: `hf_eager` or `vllm_cudagraph`.
- `achieved_mem_bw_gbps` *(float)*: Analytical memory bandwidth achieved during decode:
  $$\text{BW} = \frac{(\text{Weights} + \text{KV}(\text{seq}) + 2 \times \text{SSM\_state}) \times \text{tok/s}}{10^9}$$
- `mbu_pct` *(float)*: Model Bandwidth Utilization (% of 300 GB/s peak GDDR6 bandwidth).
- `mfu_pct` *(float)*: Model FLOPs Utilization (% of 121 TFLOPS dense BF16 peak).

### `raw_50hz_*_traces.json`
Array of trace entries logged by `vllm_energy_mfu_profiler.NVMLPowerMonitor`:
- `arch_label` *(str)*: Model architecture label.
- `model_id` *(str)*: Model repository id.
- `precision` *(str)*: Precision mode.
- `engine` *(str)*: Serving engine (`hf_eager` or `vllm_cudagraph`).
- `context_length` *(int)*: Sequence length.
- `poll_interval_s` *(float)*: Polling period ($0.02$ seconds, corresponding to 50 Hz).
- `pre_load_idle_watts` *(float)*: Container idle power baseline before model loading.
- `post_load_idle_watts` *(float)*: Idle power with model loaded.
- `samples_rel_time_s` *(list[float])*: Monotonic elapsed time in seconds from decode start.
- `samples_watts` *(list[float])*: Instantaneous board power in Watts at each sample timestamp.

---

## Measurement Protocol

1. **Hardware Isolation:** Experiments ran in independent, headless Linux containers on Modal serverless infrastructure. Each model was evaluated in its own freshly instantiated container on an NVIDIA L4 GPU (24 GB GDDR6, 72 W TDP).
2. **Repetitions & Warmup:** Phase 1 configurations were evaluated across $n=5$ independent trials; Phase 2 uses $n=5$ for Falcon3-7B and H1 and $n=3$ for Falcon3-Mamba-7B, E3, E4 and the Phase 2b runs. Phase 2 standard deviations are within one container; across containers, large-batch throughput moved by up to ~9%. Each trial used a newly generated synthetic prompt. The first decode token was omitted from decode throughput calculations to isolate steady-state generation from prefill.
3. **Power & Energy Logging:** Board power was polled at 50 Hz (20 ms interval) via NVML (`nvmlDeviceGetPowerUsage`). Total energy consumption was integrated directly from hardware cumulative energy counters (`nvmlDeviceGetTotalEnergyConsumption`). Total J/tok is the primary reported energy metric.
4. **Analytical vs Peak Memory:**
   - **Analytical Persistent State:** Theoretical recurrent state (KV cache for Attention heads + conv1d and SSM recurrent state for Mamba layers) calculated exactly from configuration dimensions. All Phase 1 memory fields named `_mb` are MiB (divided by 1024²).
   - **Peak $\Delta$VRAM:** `torch.cuda.max_memory_allocated() - weights_vram_mb`, capturing transient prefill scratchpads and intermediate activations alongside persistent state.
5. **Quality Probe Protocol:**
   - 24-passage bilingual (12 English technical and 12 Arabic technical/UAE cultural) corpus ($2,179\text{--}4,511$ scored tokens) scored for perplexity ($\Delta\text{PPL}\%$ relative to own BF16 baseline) and token-level logit $\text{KL}(P_{\text{bf16}} \parallel Q)$.
   - 200-unique-item multiple-choice zero-shot benchmark (next-token A/B/C/D scoring) spanning 4 domains $\times$ 50 genuinely unique questions: math (50 distinct linear equations), systems/ML architecture (50 distinct questions), Arabic/UAE/science knowledge (50 distinct questions), and multi-needle key-value recall (50 distinct key-value records).

---

## Scope & Limitations

1. **200-Unique-Item Evaluation Benchmark:** Although all 200 questions are distinct across the 4 domains, a 200-item multiple-choice benchmark has a binomial standard error of $\sim 1.7\text{--}3.5\%$ and is intended to detect functional degradation rather than replace multi-thousand-item general capability suites. Continuous token-level KL divergence and corpus perplexity serve as the primary fidelity metrics.
2. **Analytical MBU Metric:** Model Bandwidth Utilization (MBU %) is computed from an analytical model of weights and persistent state traffic divided by peak hardware bandwidth (300 GB/s). It does not measure raw hardware bus counters and excludes activation and logit memory traffic.
3. **Container Idle Floor Variation:** Pre-load idle power varied across serverless container allocations from 13.5 W to 35.4 W (post-load idle: 36.1 W to 44.4 W). Consequently, dynamic J/tok (which subtracts pre-load idle) is influenced by container initialization state and is reported only as a secondary metric; total J/tok is the primary metric.
4. **Batch Size Scope:** The Phase 1 files are batch size 1. Phase 2 (`results/phase2/`) covers batching with one workload shape: synthetic token-ID prompts (except E3), all requests submitted at once, equal lengths, 128 generated tokens, one prompt prefilled per scheduler step (`max_num_batched_tokens = max_model_len`). It has no realistic arrival patterns. H1's best-batch decode-energy advantage is a capacity effect: at equal batch size Falcon3-7B and H1 are within 0–7%.
5. **Summary-quality scores (Phase 2b):** one LLM judge, no human validation, Modern Standard Arabic (FLORES+) only, documents built from concatenated unrelated sentences, and summaries capped at 384 tokens. The cap allows far fewer Arabic than English characters (it cut off 97% of H1's Arabic summaries vs 53% English), so part of the Arabic/English gap comes from the cap.

---

## Citation

```bibtex
@techreport{ibrahim2026falcon7bcrossover,
  title       = {Where Does the Hybrid Pay Off? Single-Stream, Batched, and Arabic Inference Efficiency of Falcon3-7B, Falcon3-Mamba-7B, and Falcon-H1-7B on One NVIDIA L4},
  author      = {Ibrahim, Harith},
  year        = {2026},
  institution = {Independent Research},
  note        = {Empirical evaluation of Falcon3-7B, Falcon3-Mamba-7B, and Falcon-H1-7B on one NVIDIA L4 GPU}
}
```
