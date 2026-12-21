# Results v2 — Single Source of Truth (5-trial re-run, 2026-11-01)

All numbers below come from `benchmark_crossover.json`, `benchmark_quant-ablation.json`,
`benchmark_vllm_mfu.json` (re-run after external review). **Any document (paper, README, HF card,
findings log, outreach) must quote only these numbers.** v1 numbers (2-trial, 5-question probe) are
superseded and several v1 headline claims did NOT replicate — see §6.

## 0. Setup / reproducibility
- GPU: NVIDIA L4, 24 GB **GDDR6** (not HBM), 300 GB/s peak memory bandwidth, 121 TFLOPS dense BF16, 72 W TDP. Modal serverless, one model per container.
- NVIDIA driver 610.57.04 · CUDA 12.4 · torch 2.5.1+cu124 · transformers 4.57.6 · mamba_ssm 2.3.1 · causal_conv1d 1.7.0 · flash_attn 2.8.3.post2 · bitsandbytes 0.50.2 · vLLM v1 (≥0.8.5; vLLM 0.32.0 installed in image).
- Fused Mamba kernels confirmed active at runtime for all HF eager runs (`fused_kernels_active: true`; "fast path for FalconH1" log line).
- Model revisions: Falcon3-7B-Instruct `1e57a0ecd176c7c139f289c60a74e57f887c3dfb`; Falcon3-Mamba-7B-Instruct `79268d5c8e650ec0ec24aad2729bfc906f569580`; Falcon-H1-7B-Instruct `41e72f27effbab80cd45b6e884688452253a3686`.
- Protocol: batch size 1, 128 decode tokens (127 measured after the first), greedy, **n = 5 trials**, mean ± std. Random synthetic prompts, distinct per trial. vLLM: CUDA graphs on, `enable_prefix_caching=False`, `max_num_seqs=8`, `gpu_memory_utilization=0.92`.
- Energy: NVML board power sampled at 50 Hz plus NVML cumulative energy counter. **Total J/tok is the primary metric.** Dynamic J/tok subtracts a pre-load idle floor that varied from 13.5 W to 35.4 W across containers (post-load idle 36–44 W), so dynamic J/tok is reported as secondary only. Raw traces: `results/raw_50hz_*_traces.json`.
- Memory: two quantities are reported. (1) **Analytical persistent state** = KV cache + SSM conv/recurrent state from model config. (2) **Peak ΔVRAM** = `torch.cuda.max_memory_allocated` − weights, which includes transient prefill workspace/activations.
- MBU is an **analytical estimate**: bytes/token = weights + KV(avg seq) + 2×SSM state, × decode tok/s ÷ 300 GB/s. It ignores activations, logits and kernel inefficiency, so treat it as a model-based estimate rather than a hardware counter.
- Quality: dense PPL and token-level KL(P_bf16‖Q) on a **24-passage bilingual (12 EN / 12 AR) corpus** — 2,179 to 4,511 scored tokens depending on tokenizer (`Falcon-H1-7B`: 2,179; `Falcon3-7B`: 3,751; `Falcon3-Mamba-7B`: 4,511); SE for ΔPPL is passage-level (n=24 passages), SE for KL is token-level. Plus a **200-unique-item deterministic zero-shot multiple-choice benchmark** (next-token A/B/C/D scoring, zero template/option-rotation repetition) over 4 domains × 50 unique items: math (50 unique linear equations), systems & ML architecture (50 unique conceptual/quantitative questions), Arabic/UAE & science knowledge (50 unique questions), and multi-needle key-value recall (50 unique registries). Binomial SE ($\sqrt{p(1-p)/200}$) is reported across the 200 independent items.

## 1. HF eager BF16 crossover (n=5)
| Model | Ctx | TTFT ms | Decode tok/s | Persist. state MiB (analytical) | Peak VRAM MiB | Total J/tok |
|---|---:|---:|---:|---:|---:|---:|
| Falcon3-7B | 512 | 153.5±7.0 | 16.43±0.03 | 56 | 14492.4 | 4.376±0.034 |
| Falcon3-7B | 2048 | 552.0±6.2 | 15.91±0.02 | 224 | 14900.5 | 4.529±0.011 |
| Falcon3-7B | 4096 | 1247.5±7.8 | 15.30±0.01 | 448 | 15444.6 | 4.714±0.015 |
| Falcon3-7B | 8192 | 2674.1±23.1 | 14.19±0.03 | 896 | 16532.8 | 5.074±0.012 |
| Falcon3-7B | 16384 | 5695.5±20.5 | 11.90±0.04 | 1792 | 18709.2 | 6.052±0.027 |
| Falcon3-Mamba-7B | 512 | 225.0±5.2 | 9.38±0.03 | 20 | 14258.4 | 7.005±0.110 |
| Falcon3-Mamba-7B | 2048 | 819.9±8.6 | 9.45±0.04 | 20 | 14853.9 | 6.788±0.084 |
| Falcon3-Mamba-7B | 4096 | 1779.7±3.6 | 9.48±0.02 | 20 | 15648.0 | 7.075±0.045 |
| Falcon3-Mamba-7B | 8192 | 3605.4±56.5 | 9.51±0.06 | 20 | 17236.1 | 7.035±0.063 |
| Falcon3-Mamba-7B | 16384 | 7089.0±179.8 | 9.41±0.08 | 20 | 20412.4 | 7.045±0.185 |
| Falcon-H1-7B | 512 | 258.2±175.4† | 9.02±0.05 | 89 | 14674.1 | 7.044±0.213 |
| Falcon-H1-7B | 2048 | 680.4±12.5 | 9.06±0.08 | 155 | 14902.9 | 7.489±0.115 |
| Falcon-H1-7B | 4096 | 1593.0±101.3 | 9.11±0.05 | 243 | 15208.0 | 7.604±0.053 |
| Falcon-H1-7B | 8192 | 3259.3±46.1 | 8.96±0.03 | 419 | 15818.1 | 7.676±0.124 |
| Falcon-H1-7B | 16384 | 6892.5±73.0 | 9.03±0.07 | 771 | 17038.4 | 7.855±0.138 |

† H1 TTFT std at 512 and 4096 comes from a first-trial cold-shape spike. Re-run with per-trial logging (Phase 2b, §3b): 194.6±5.6 ms at 512 and 1,573.5±7.3 ms at 4096 excluding trial 1. The published n=5 values are left unchanged.

Static weights (MiB): Falcon3-7B 14220.3 · Falcon3-Mamba-7B 13896.7 · Falcon-H1-7B 14477.3.

Supported statements:
- Falcon3-7B eager decode drops 27.6% (16.43→11.90 tok/s) and total J/tok rises 38.3% (4.38→6.05) from 512 to 16K. Mamba and H1 eager decode is flat within ~1.7% (1.4–1.7%) across 512–16K.
- **In HF eager, Falcon3-7B is faster and more energy-efficient than both SSM-based models at every measured context up to 16K.** The eager gap is dominated by framework/launch overhead (see §3), so Table 1 characterises HF eager execution, not the architectures.
- Analytical persistent state at 16K: Falcon3-7B 1792 MiB, H1 771 MiB (2.3× smaller), Mamba 20 MiB (constant).
- Peak VRAM: Falcon3 vs H1 are at **near-parity around 2K** (14900.5 vs 14902.9 MiB, a 2.4 MiB difference at one sweep point; nothing measured between 512 and 4K). At 16K H1 peak is 1,671 MiB lower (17038.4 vs 18709.2).
- Mamba peak ΔVRAM grows to ~6,516 MiB at 16K while its persistent state is 20 MiB → this growth is **transient prefill workspace** in the HF path, not recurrent state.

## 2. Quantization ablation (n=5 latency; quality metrics context-independent)
| Model | Precision | Weights MiB | ΔPPL % ±SE | KL ±SE | Top-1 % | Probe acc % ±SE | Decode tok/s @8K | J/tok @8K | Peak VRAM @8K MiB | TTFT @2K ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Falcon3-7B | bf16 | 14220.3 | 0 | 0 | 100 | 75.0±3.1 | 14.19±0.03 | 5.074±0.012 | 16532.8 | 552.0 |
| Falcon3-7B | int4_uniform | 4808.4 | −2.86±1.94 | 0.169±0.009 | 82.2 | 71.0±3.2 | 18.58±0.09 | 3.851±0.021 | 7120.8 | 634.1 |
| Falcon3-Mamba-7B | bf16 | 13896.7 | 0 | 0 | 100 | 50.0±3.5 | 9.51±0.06 | 7.035±0.063 | 17236.1 | 819.9 |
| Falcon3-Mamba-7B | int4_uniform | 4359.0 | +2.95±0.85 | 0.063±0.002 | 88.3 | 55.5±3.5 | 7.29±0.02 | 6.635±0.021 | 7698.5 | 916.0 |
| Falcon3-Mamba-7B | int4_mixed_ssm | 13880.7 | −0.28±0.21 | 0.0045±0.0001 | 97.5 | 49.0±3.5 | 7.12±0.03 | 8.271±0.035 | 17220.1 | 838.5 |
| Falcon-H1-7B | bf16 | 14477.3 | 0 | 0 | 100 | 90.0±2.1 | 8.96±0.03 | 7.676±0.124 | 15818.1 | 680.4 |
| Falcon-H1-7B | int4_uniform | 4874.2 | +2.38±1.62 | 0.110±0.006 | 84.5 | 93.5±1.7 | 6.66±0.02 | 7.301±0.080 | 6215.0 | 736.4 |
| Falcon-H1-7B | int4_mixed_ssm | 6739.7 | +1.96±1.18 | 0.091±0.004 | 85.6 | 93.0±1.8 | 6.64±0.05 | 8.162±0.086 | 8080.5 | 735.1 |

Supported statements:
- **No accuracy collapse.** Probe accuracy differences across the 200 unique items are at most ~1.7 SE for every model (no per-item data was kept, so no paired test) (Mamba 50.0% → 55.5% → 49.0%; H1 90.0% → 93.5% → 93.0%; Falcon3 75.0% → 71.0%). The v1 "80% → 40%" Mamba collapse (4/5 → 2/5) does not replicate.
- int4_mixed_ssm on Falcon3-Mamba-7B quantizes almost nothing (13,880.7 vs 13,896.7 MiB) — it is essentially BF16 and is reported only as a control confirming that the skip-list protects the SSM path (KL 0.0045).
- On Falcon-H1-7B, int4_mixed_ssm keeps Mamba projections in BF16 and NF4-quantizes attention/MLP: weights 14,477 → 6,740 MiB (−53.4%). vs int4_uniform it has **17.4% lower KL divergence** (0.091±0.004 vs 0.110±0.006 across 2,179 tokens; token-level SEs ignore within-passage correlation and pairing, so read as lower on average, not a significance result), lower but not significantly different ΔPPL (+1.96±1.18% vs +2.38±1.62%), and slightly higher top-1 agreement (85.6% vs 84.5%). It costs 1,866 MiB more weight memory, and is **slower-or-equal and less energy-efficient** than uniform at 8K (8.16 vs 7.30 J/tok). TTFT is equal at 2K/8K (735 vs 736 ms; the 512 difference has std 212 ms and is noise).
- Peak VRAM for H1 int4_mixed_ssm reaches 8,080 MiB at 8K and 7,001 MiB at 512 → **"fits on an 8 GB GPU" is not supported** (not tested; peak is 8,080 MiB = 7.9 GiB at 8K on this allocator, too close to 8 GB to fit with a CUDA context).
- bitsandbytes NF4 in HF eager slows the SSM models' decode (H1 9.0 → 6.6 tok/s, Mamba 9.5 → 7.1–7.3) while speeding up Falcon3-7B (14.2 → 18.6 tok/s at 8K, −24% J/tok).
- Falcon3-7B int4_uniform ΔPPL is slightly negative (−2.86±1.94%) across the 24 passages; token-level KL (0.169±0.009) is the primary fidelity signal and is the largest of all models.

## 3. vLLM (CUDA graphs) vs HF eager (n=5, BF16)
| Model | Ctx | Engine | TTFT ms | Decode tok/s | Total J/tok | MBU % (analytical) |
|---|---:|---|---:|---:|---:|---:|
| Falcon3-7B | 512 | hf_eager | 153.5±7.0 | 16.43±0.03 | 4.376±0.034 | 82.0 |
| Falcon3-7B | 512 | vllm | 146.8±4.8 | 17.54±0.02 | 4.079±0.063 | 87.6 |
| Falcon3-7B | 2048 | hf_eager | 552.0±6.2 | 15.91±0.02 | 4.529±0.011 | 80.4 |
| Falcon3-7B | 2048 | vllm | 554.4±6.1 | 17.34±0.02 | 4.145±0.017 | 87.6 |
| Falcon3-7B | 8192 | hf_eager | 2674.1±23.1 | 14.19±0.03 | 5.074±0.012 | 75.0 |
| Falcon3-7B | 8192 | vllm | 2367.3±26.9 | 16.55±0.02 | 4.348±0.011 | 87.5 |
| Falcon3-Mamba-7B | 512 | hf_eager | 225.0±5.2 | 9.38±0.03 | 7.005±0.110 | 45.7 |
| Falcon3-Mamba-7B | 512 | vllm | 221.9±6.5 | 17.26±0.04 | 4.140±0.062 | 84.1 |
| Falcon3-Mamba-7B | 2048 | hf_eager | 819.9±8.6 | 9.45±0.04 | 6.788±0.084 | 46.0 |
| Falcon3-Mamba-7B | 2048 | vllm | 859.9±11.7 | 17.29±0.01 | 4.152±0.012 | 84.3 |
| Falcon3-Mamba-7B | 8192 | hf_eager | 3605.4±56.5 | 9.51±0.06 | 7.035±0.063 | 46.3 |
| Falcon3-Mamba-7B | 8192 | vllm | 3354.2±15.0 | 17.27±0.01 | 4.152±0.012 | 84.2 |
| Falcon-H1-7B | 512 | hf_eager | 258.2±175.4 | 9.02±0.05 | 7.044±0.213 | 46.0 |
| Falcon-H1-7B | 512 | vllm | 176.2±9.7 | 16.59±0.02 | 4.294±0.089 | 84.8 |
| Falcon-H1-7B | 2048 | hf_eager | 680.4±12.5 | 9.06±0.08 | 7.489±0.115 | 46.4 |
| Falcon-H1-7B | 2048 | vllm | 623.0±6.8 | 16.42±0.03 | 4.390±0.010 | 84.4 |
| Falcon-H1-7B | 8192 | hf_eager | 3259.3±46.1 | 8.96±0.03 | 7.676±0.124 | 46.7 |
| Falcon-H1-7B | 8192 | vllm | 2643.0±8.9 | 16.15±0.05 | 4.450±0.019 | 84.5 |

MFU is 0.11–0.24% everywhere (batch-1 decode is memory-bound); include the column for completeness. (2026-12-05: MFU now counts attention FLOPs per query head, not per KV head, and H1's eager MBU uses its 2 KV heads from the config instead of 4: H1 eager MBU at 8K 47.9 → 46.7%. `src/recompute_mfu.py`, `src/recompute_hf_roofline.py`.)

Supported statements:
- vLLM CUDA graphs speed up decode **1.8–1.9×** for Mamba (9.38→17.26 at 512; 9.51→17.27 at 8K) and H1 (9.02→16.59; 8.96→16.15) vs **1.07–1.17×** for Falcon3-7B, cutting total J/tok by 39–41% (Mamba) and 39–42% (H1). This shows the eager gap is mostly host/launch overhead; the Phase 2 E4 profiler trace measures it directly (GPU idle 55–59% per SSM decode step, §3b).
- Under vLLM at 8K: **Falcon3-Mamba-7B is fastest and most efficient** (17.27±0.01 tok/s, 4.152 J/tok), ahead of Falcon3-7B (16.55±0.02, 4.348) by 4.4% in speed and 4.5% in energy — a gap far larger than run-to-run std. **Falcon-H1-7B does NOT overtake Falcon3-7B** at 8K (16.15±0.05 vs 16.55±0.02 tok/s; 4.450 vs 4.348 J/tok); it trails by ~2.4%. Falcon3-7B leads H1 at every measured context in vLLM.
- Trend: Falcon3-7B vLLM decode falls 5.6% from 512 to 8K; Mamba is flat; H1 falls 2.7%. Extrapolating beyond 8K is not supported by data.
- Analytical MBU: Falcon3-7B ~87.5%, Mamba ~84.2%, H1 ~84.5% under vLLM; eager SSM models ~46%. These are model-based estimates (see §0).
- vLLM config note. Phase 1's CUDA 12.4 setup: the default `max_num_seqs=256` reserved Mamba state for 256 sequences and ran out of memory for H1; `max_num_seqs=8` fixed it, and the FlashInfer JIT sampler failed with `--compress-mode=size` (workaround `VLLM_USE_FLASHINFER_SAMPLER=0`). On vLLM 0.32 (Phase 2): hybrids need `max_num_seqs` ≤ the number of Mamba cache blocks or the engine refuses to start (58 for H1 at 16K, `gpu_memory_utilization=0.92`); Falcon3-Mamba-7B ran with 256 at 2K/8K.

## 3b. Phase 2: batched vLLM serving (2026-12-04/05, vLLM 0.32.0, same L4)
Sources: `results/phase2/*.json`; narrative and caveats in `research_findings_log.md` §2.3–2.9; plan in `PHASE2_PLAN.md`.
Protocol: synthetic token-ID prompts, all B requests submitted at once, greedy, `ignore_eos`, prefix caching off, `gpu_memory_utilization=0.92`, `max_model_len = ctx + 192`, `max_num_batched_tokens = max_model_len`. **Decode** J/tok and tok/s come from 128-vs-64-token length differencing (E2b; supersedes E2's prefill subtraction). Because vLLM prefills about one prompt per step, this isolates full-batch decode only while B ≤ 64 (the short run); Mamba B=128/256 were re-measured with 448-vs-320 tokens (E2c, `e2c_mamba_long_decode.json`). **End-to-end** J/tok = energy of the full 128-token run (prefill included) / generated tokens. Energy from the NVML hardware counter. n=5 (Falcon3, H1), n=3 (Mamba, E3, E4). Standard deviations are within one container; across containers large-batch throughput moved up to ~9% (the no-op `fp8_keep_mamba` engine).

**E1 capacity** (vLLM-reported max concurrent sequences): Falcon3-7B 22.4 / 5.45 / 2.09, H1 24.3 / 10.1 / 4.92, Mamba 308 / 302 / 268 at 2K / 8K / 16K. H1/Falcon3 = 1.09x / **1.86x** / **2.35x**. Capacity+1 points confirm the limit at 8K and 16K and for H1 at 2K (throughput drops 21–37%); Falcon3 at 2K fits 23, because vLLM sizes capacity at N+192 tokens while the run uses N+128. Mamba's large-batch engines (max_num_seqs=256) report 267 (8K) and 274 (2K).

**E2b best-B decode vs end-to-end (Falcon3 / H1):**
| Ctx | Decode J/tok | Ratio | End-to-end J/tok | Ratio |
|---|---|---:|---|---:|
| 2K | 0.277 (B=22) / 0.270 (B=24) | 1.02x | 0.600 / 0.645 | Falcon3 7% lower |
| 8K | 1.137 (B=5) / 0.628 (B=10) | **1.81x** | 2.46 / 2.13 | **1.16x** |
| 16K | 2.590 (B=2) / 1.424 (B=4) | **1.82x** | 5.40 / 4.53 | **1.19x** |

**The best-B ratio is a batch-size (capacity) effect.** At equal B the two are within 0–7%: 8K B=4 1.286 / 1.252 (1.03x); 16K B=2 2.590 / 2.432 (1.07x); 2K B=16 0.336 / 0.348 (Falcon3 4% lower); B=1 within 0–4% at every context.
- 8K headline repeated in a second container (1.141 / 0.638) and in E4's BF16 engines (1.099 / 0.626): ratio 1.76–1.81x.
- Board power is 70.8–73.0 W at every point, so J/tok ≈ 72 W / throughput (one result, not two).
- Mamba decode: B=64 804 tok/s, 0.090 J/tok (2K) and 790 tok/s, 0.091 J/tok (8K). B=128/256 re-measured with 448-vs-320 tokens (E2c): 2K 1,245 / 1,579 tok/s at B=128/256 (0.058 / 0.046 J/tok); 8K 1,267 / 1,502 tok/s (0.057 / 0.048 J/tok). The earlier 64-vs-128 values at B=128/256 (up to 1,615 tok/s, 0.046 J/tok) are methodologically invalid (early requests can finish the short run while later prompts are still prefilling), but in practice they were within 4% of the re-measured values in both tok/s and J/tok. End-to-end its lead disappears (2K 0.620 vs 0.600 Falcon3; 8K 2.04–2.14 vs 2.13 H1) because its prefill is ~1.4–1.5x slower. Quality gap (50% vs 90% on the 200-item suite) still applies.

**E3 same content, Arabic vs English (FLORES+, energy per document, J; Falcon3 / H1 / Mamba):** EN ~4K 52 / 61 / 71; AR ~4K 125 / **64** / 182; EN ~16K 179 / **149** / 173; AR ~16K 502 / **166** / 586. Arabic ~16K throughput: H1 1,561 docs/h vs 514 (Falcon3) and 440 (Mamba). Mechanism: tokenizer (H1 needs 4,636 tokens per ~16K-char Arabic doc vs 12,487 Falcon3, 16,350 Mamba: 2.7x; 2.9x on the Phase 1 24-passage corpus) compounded by state/capacity. Output is a fixed 128 tokens per document, which is ~3x more Arabic characters for H1 (6,111 vs 1,984 for Falcon3 at ~16K).

**E4 online FP8 (W8A8 per-tensor) at 8K:**
| Config | Weights GiB | Capacity | B=1 tok/s | Decode J/tok at cap. | End-to-end J/tok | ΔPPL |
|---|---:|---:|---:|---:|---:|---:|
| Falcon3 BF16 / FP8 | 13.93 / 7.75 | 5.5 / 12.0 | 16.5 / 26.9 | 1.099 / 0.486 | 2.46 / **1.51** | −0.80% |
| H1 BF16 / FP8 | 14.23 / 8.06 | 10.1 / 23.0 | 16.1 / 26.1 | 0.626 / 0.369 | 2.13 / 1.57 | +2.05% |
| H1 FP8, Mamba mixer BF16 | 9.14 | 20.9 | 23.1 | **0.308** | 1.52 | +1.31% |
- With FP8, end-to-end energy at 8K ties (Falcon3 1.51 vs H1 1.52–1.57); at capacity H1 keeps 1.3–1.6x lower decode J/tok (B=23/20 vs 12) and ~1.7–1.9x capacity.
- Protecting H1's Mamba mixer lowers the PPL drift by about a third (+1.31% vs +2.05% corpus-level; per-passage means 1.53% vs 2.54%, paired difference 1.00 ± 0.54 points, 14/24 passages better, ~1.9 SE, suggestive) for +1.08 GiB. It is 11% slower at B=1 (23.1 vs 26.1 tok/s); at capacity (233 vs 195 tok/s at B=20 vs 23) the difference is within container noise.
- vLLM's online FP8 quantizes **0 layers** of Falcon3-Mamba-7B (identical to BF16).
- vLLM BF16 PPL reproduces Phase 1 HF PPL within 0.5%.

**E4 eager profiler control (HF eager, Phase 1 stack, 2K, B=1):** GPU busy 61 / 64 / 59 ms per token for Falcon3 / H1 / Mamba, while wall time is 64 / 142 / 143 ms: the GPU is **idle 55–59% of each SSM decode step** (5% for Falcon3), waiting on ~3,000 host-issued kernels per token (median 1.6–1.7 µs each). This directly supports the launch-overhead explanation for the eager gap (§3). Host-dependent: this container's eager SSM decode was 7.0 tok/s vs 9.0–9.5 in Phase 1; at Phase 1's step time (~106 ms) the same 59–64 ms of kernels implies ~40–45% idle. Falcon3's host time per step (~1,200 launches) roughly equals its GPU time, so it is near the launch-bound edge too. (`e4_eager_profiler.json`'s in-container busy fraction of 0.99 is superseded by the trace analysis.)

**Phase 2b follow-ups (2026-12-06; `results/phase2/phase2b_summary.json`, log §2.8):**
- **Throughput vs steady-state TPOT** (`plots/phase2_throughput_vs_tpot.png`, from E2b/E2c): within capacity, the steady-state decode step (after all prompts are prefilled) stays 58–90 ms for Falcon3 and H1 at 2K–16K, so capacity (memory), not a 100 ms TPOT target, is the binding limit on one L4. Mamba's step at B=256 is 162–170 ms (E2c). Stalls while other requests prefill (about one prompt's prefill per later request, 0.5–5.6 s per prompt at 2K–16K) are not captured.
- **Capacity sensitivity:** at `gpu_memory_utilization` 0.90 / 0.92 / 0.94, H1/Falcon3 = 1.07 / 1.09 / 1.10x (2K), 1.87 / 1.86 / 1.87x (8K), 2.35 / 2.35 / 2.32x (16K). Absolute capacities move ~±10–20%; the ratio does not.
- **Official TII 4-bit checkpoints at 8K:**

| Config | Weights GiB | Capacity | B=1 tok/s | Decode J/tok at cap. | End-to-end J/tok | PPL vs vLLM BF16 |
|---|---:|---:|---:|---:|---:|---:|
| Falcon3 GPTQ-Int4 | 4.74 | 15.7 | 46.3 | 0.365 (B=15) | 1.95 | +5.57% |
| Falcon3 AWQ | 4.76 | 15.7 | 46.2 | 0.348 (B=15) | 1.94 | +5.32% |
| H1 GPTQ-Int4 / Int8 | — | — | — | — | — | not servable |

  4-bit Falcon3 reaches H1-FP8-level decode energy (0.35–0.37 vs 0.31–0.37 J) at 2.6–4.3x the perplexity cost, and is worse end-to-end than Falcon3 FP8 (1.94 vs 1.51 J). TII's H1 GPTQ checkpoints use `desc_act=True`, which vLLM 0.32 refuses; the Int4 config also caps `max_position_embeddings` at 8192 (base model: 262,144).
- **H1 TTFT re-run (HF eager, Phase 1 function, n=5, per-trial):** trial 1 at each new length is a cold-shape spike (677 ms at 512; 1,762 ms at 4096). Excluding it: **194.6 ± 5.6 ms (512)** and **1,573.5 ± 7.3 ms (4096)**. This resolves the Table 1 std (258.2 ± 175.4 and 1,593.0 ± 101.3).
- **Summary quality (E3b; judge Qwen2.5-72B-Instruct-AWQ; 32 docs per model × language; 1–5; mean):**

| Model | EN faith / cov / fluency | AR faith / cov / fluency / language | AR summaries drifting into English |
|---|---|---|---:|
| Falcon3-7B | 4.00 / 3.12 / 5.00 | 3.03 / 1.34 / 4.06 / 4.62 | 0/32 |
| Falcon-H1-7B | 4.38 / 3.50 / 4.97 | 3.56 / 2.75 / 3.69 / 3.44 | 11/32 |
| Falcon3-Mamba-7B | 1.62 / 1.53 / 3.06 | 1.19 / 1.09 / 2.28 / 4.91 | 0/32 |

  Same content, every model scores lower in Arabic, but the 384-token cap confounds this: it allows ~490 Arabic characters for Falcon3 and ~380 for Mamba vs ~1,800 in English, the judge was not told about it, and it was hit by 97% of H1's Arabic summaries vs 53% English (Mamba 97% vs 75%; Falcon3 28% vs 19%). H1 leads clearly on Arabic coverage (2.75 ± 0.12 vs 1.34 ± 0.10); its faithfulness lead (3.56 vs 3.03) is within ~1.6 SE, Falcon3 scores higher on Arabic fluency and language, and 11/32 of H1's Arabic summaries switch to English part-way. Falcon3's Arabic summaries mostly restate the opening. Mamba scores ≤1.6/5 on faithfulness in both languages, so its per-token energy lead does not come with usable output. One LLM judge, no human check; FLORES+ documents are concatenated unrelated sentences.

Not claimed: TTFT/latency under realistic arrivals in the paper's batched runs (all requests are submitted at once; the TPOT plot excludes prefill stalls and queueing; a limited open-loop test is in section 3d), dialectal Arabic, or human-validated summary quality.

## 3c. Phase 3: mixed Arabic-English documents (2026-12-17, vLLM 0.32.0, same L4; not in the paper)
`src/mixed_language_tokens.py` and `modal_vllm_batching.py --stage mixed`. The 12 `ar16k` FLORES+ documents, each sentence taken in Arabic or English so that 0/25/50/75/100% of sentences are Arabic (interleaved; the block layout changes token counts by under 1.5%). Same protocol as E3: all documents at once, 128 generated tokens, n=3. Instruction in the majority language (English at 50%).

| Arabic share | Falcon3-7B tokens / J per doc | Falcon3-Mamba-7B | Falcon-H1-7B |
|---|---|---|---|
| 0% | 45,021 / 172.3 | 45,447 / 164.5 | 47,163 / 151.5 |
| 25% | 70,814 / 229.7 | 82,495 / 261.4 | 49,268 / 156.0 |
| 50% | 97,603 / 331.7 | 121,222 / 358.8 | 51,460 / 161.0 |
| 75% | 124,015 / 432.5 | 159,035 / 459.4 | 53,559 / 165.0 |
| 100% | 149,848 / 494.2 | 196,197 / 551.5 | 55,632 / 168.7 |

Controls: the 0% and 100% rows reproduce E3 (identical token counts) with energy per document within +1.8%/+1.6% (H1), -3.7%/-1.6% (Falcon3-7B) and -4.9%/-5.9% (Falcon3-Mamba-7B), consistent with the cross-container drift in section 0. Documents per hour: H1 1,707 to 1,532; Falcon3-7B 1,502 to 522; Falcon3-Mamba-7B 1,567 to 468. Limits: sentence-level mixing, not code-switching inside a sentence; fixed decode length, so no quality measurement; one container per model.

## 3d. Phase 3: tail latency under open-loop Poisson arrivals (2026-12-20, vLLM 0.32.0, same L4; not in the paper)
`modal_vllm_batching.py --stage latency-cal` then `--stage latency`; `src/analyze_latency.py`. Async engine, max_num_seqs=64, no prefix caching, synthetic token-ID prompts of 2,048 or 8,192 tokens, 128 forced output tokens. Each container first measures burst saturation (32 requests at t=0, twice), then runs Poisson arrivals at five common absolute rates per context: 0.5, 0.75, 0.9, 1.1 and 1.3x Falcon3-7B's burst saturation. 64 requests per run at 2K (3 repeats, 192 per point) and 40 at 8K (2 repeats, 80 per point). Latency is client-side from each request's scheduled arrival; energy is the NVML counter over the whole run window, idle gaps included. Arrival sequences are identical across models at a given rate.

Burst saturation (req/s): 2K Falcon3-7B 0.862, Falcon3-Mamba-7B 0.745, H1 0.813; 8K 0.220 / 0.264 / 0.253 (J/token in the burst: 2K 0.65 / 0.75 / 0.69; 8K 2.55 / 2.12 / 2.22).

8K, pooled over repeats (TTFT p95 s / TPOT p95 ms / end-to-end p95 s / J per token over the window):

| Rate (req/s) | Falcon3-7B | Falcon3-Mamba-7B | Falcon-H1-7B |
|---|---|---|---|
| 0.110 | 4.6 / 152 / 21.9 / 4.83 | 9.7 / 208 / 33.1 / 4.83 | 5.2 / 180 / 25.5 / 4.88 |
| 0.165 | 22.6 / 157 / 41.1 / 3.00 | 19.7 / 564 / 80.0 / 2.93 | 13.0 / 276 / 41.6 / 2.93 |
| 0.198 | 34.0 / 156 / 50.9 / 2.81 | 20.1 / 917 / 125.7 / 2.59 | 16.9 / 279 / 51.5 / 2.60 |
| 0.242 | 36.0 / 156 / 48.1 / 2.85 | 30.3 / 458 / 72.9 / 2.79 | 26.0 / 267 / 52.4 / 2.76 |
| 0.286 | 56.4 / 157 / 73.3 / 2.66 | 31.5 / 998 / 138.6 / 2.33 | 35.4 / 280 / 62.1 / 2.37 |

2K: Falcon3-7B has the lowest TTFT p95 at every rate (1.33 to 8.63 s vs H1 1.73 to 12.0 s and Mamba 4.0 to 10.4 s over 0.43-1.12 req/s); TPOT p95 is 134-182 ms (Falcon3-7B), 161-201 ms (H1) and 210-500 ms (Mamba); J/token over the window falls from 1.47 to 0.65 and the models are within about 4% of each other.

Reading: H1's larger concurrent-sequence capacity cuts queueing at 8K near saturation (TTFT p95 25-50% lower than Falcon3-7B once load reaches about 0.165 req/s), but it runs larger batches, so its TPOT p95 is about 1.8x higher (about 275 vs 155 ms) and end-to-end p95 is about equal until overload (62 vs 73 s at 0.286 req/s). Falcon3-Mamba-7B has the worst tails, plausibly because its slower prefill stalls decoding (not tested). Limits: the 8K points rest on 80 requests and some curves are not monotonic; rates above a model's saturation give finite-run values that depend on the request count; synthetic prompts and fixed output length; one container per model; TTFT is client-side. Energy per token over the window is dominated by load (idle power spread over tokens), not by model.

## 4. Idle power reconciliation
Pre-load idle floor per container: Falcon3 13.5–16.4 W; Mamba 33.4–35.4 W; H1 29.9–35.3 W (varies by container start state). Post-load idle (weights + CUDA context resident): 36.1–43.6 W in the HF containers, 44.4 W in the vLLM containers. Older documents' 16.16 W / 18.28–19.51 W values are from different containers in v1. Because the floor is container-dependent, dynamic J/tok is not compared across models.

## 5. What to call things
- Don't cite IEEE P1959/P1960: the project titles could not be verified, and the NVML method doesn't need them.
- Phase 1 memory is MiB (code divides by 1024²); vLLM reports GiB. Don't write GB.
- H1's batched energy win is a capacity effect (same-B within 0–7%) plus a tokenizer effect on Arabic; don't present it as cheaper decode steps.
- "show", not "prove". "near-parity around 2K", not "exact crossover". "within noise" where SE overlaps.
- L4 memory is GDDR6.

## 6. v1 claims that are withdrawn
1. "Uniform INT4 collapses Falcon3-Mamba accuracy 80%→40%" — withdrawn (5-item probe; does not replicate on the 200-unique-item benchmark).
2. "int4_mixed_ssm: zero accuracy loss / 100% retained" — withdrawn; accuracy probe does not separate recipes; KL and ΔPPL are non-zero.
3. "int4_mixed_ssm recovers Mamba" as a compression recipe — reframed as a control (no compression).
4. "Falcon-H1 overtakes Falcon3-7B at 8K under vLLM" — withdrawn; H1 trails by 2.4%. (Falcon3-Mamba-7B does lead.)
5. "Exact VRAM crossover at N=2048" — softened to near-parity around 2K.
6. "47.8% faster TTFT for int4_mixed_ssm" — withdrawn (noise at 512; equal at 2K/8K).
7. "Fits/unlocks Falcon-H1 on 8 GB GPUs" — withdrawn (peak 7,001–8,080 MiB; untested on 8 GB hardware).
8. "300 GB/s HBM" — corrected to GDDR6. "94.4% MBU" for Falcon3 vLLM — was inflated by prefix-cache reuse of the TTFT prompt; v2 is 87.5% (analytical).
9. "2.36–2.54× vLLM speedup" — v2 is 1.8–1.9× (v2 eager baseline is faster: 9.0–9.5 tok/s vs v1 7.0 tok/s; v1 eager numbers are superseded).
