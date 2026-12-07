# Research & Engineering Findings Log
**Project:** *The 3-Architecture Crossover & Hybrid Quantization Study (`Falcon3` vs. `Falcon3-Mamba` vs. `Falcon-H1`)*  
**Author:** Harith Ibrahim ([ORCID: `0009-0008-2204-7324`](https://orcid.org/0009-0008-2204-7324) · [Google Scholar](https://scholar.google.co.uk/citations?user=D0ZI6BoAAAAJ))  
**GitHub Repository:** [`HarithSami/falcon-hybrid-crossover-benchmark`](https://github.com/HarithSami/falcon-hybrid-crossover-benchmark)  
**Purpose:** Living lab notebook documenting empirical findings, model architecture behaviors, quantization parameters, CUDA kernel/ABI discoveries, and hardware energy telemetry insights for our benchmark publication and open-source **vLLM Energy/MFU Instrumentation** release.

---

## 0. v2 Re-Run After External Review (2026-11-01)

Following external peer review, we executed a rigorous **5-trial re-run ($n=5$)** with randomized prompt sequences per trial, expanded our evaluation corpus to 24 bilingual passages ($2,179\text{--}4,511$ scored tokens) and our functional quality suite from 5 items to a **200-unique-item zero-shot benchmark** across 4 domains (50 unique items per domain, zero template rotations), and synchronized 50 Hz NVML power sampling with hardware cumulative energy counter telemetry on isolated Modal NVIDIA L4 containers.

> [!IMPORTANT]
> **Single Source of Truth:** All authoritative numbers are documented in [`results/RESULTS.md`](results/RESULTS.md). The preliminary v1 tables below in Section 3 are preserved for historical provenance but are **superseded**.

### 0.1 Summary of Withdrawn v1 Claims
1. **"Uniform INT4 collapses Falcon3-Mamba accuracy 80% $\rightarrow$ 40%" — WITHDRAWN.**  
   The v1 observation was an artifact of an under-powered 5-question probe ($4/5 \rightarrow 2/5$). In the v2 evaluation ($N=200$ unique items), accuracy differences across precisions remain within $\sim 1\text{--}1.5$ standard errors for all three models (`Falcon3-Mamba-7B`: $50.0\% \rightarrow 55.5\% \rightarrow 49.0\%$; `Falcon-H1-7B`: $90.0\% \rightarrow 93.5\% \rightarrow 93.0\%$).
2. **"int4_mixed_ssm: zero accuracy loss / 100% retained" — WITHDRAWN.**  
   A 200-item multiple-choice probe cannot statistically separate the two 4-bit recipes; token-level KL divergence ($\text{KL} = 0.091 \pm 0.004$) and relative perplexity drift ($\Delta\text{PPL} = +1.96 \pm 1.18\%$) are non-zero.
3. **"int4_mixed_ssm recovers Mamba" as a compression recipe — REFRAMED AS CONTROL.**  
   Pure Mamba contains no non-recurrent attention or MLP blocks. Skipping `mamba` modules leaves static weights virtually untouched ($13,880.7\text{ MB}$ vs. $13,896.7\text{ MB}$). It is reported solely as a positive control confirming that the skip-list protects the SSM branch ($\text{KL} = 0.005$).
4. **"Falcon-H1 overtakes Falcon3-7B at 8K under vLLM" — WITHDRAWN.**  
   Under vLLM at 8K context, `Falcon-H1-7B` decode throughput trails `Falcon3-7B` by $\sim 2.4\%$ ($16.15 \pm 0.05$ vs. $16.55 \pm 0.02\text{ tok/s}$; $4.450$ vs. $4.348\text{ J/tok}$). `Falcon3-7B` leads `Falcon-H1-7B` at every measured context length in vLLM. However, `Falcon3-Mamba-7B` *does* lead `Falcon3-7B` at 8K ($17.27 \pm 0.01\text{ tok/s}$, $4.152\text{ J/tok}$).
5. **"Exact VRAM crossover at $N=2,048$" — SOFTENED TO NEAR-PARITY AROUND 2K.**  
   At 2048 context, `Falcon3-7B` peak VRAM is $14,900.5\text{ MB}$ vs. $14,902.9\text{ MB}$ for `Falcon-H1-7B` (a $2.4\text{ MB}$ difference at a single sweep point; nothing was measured between 512 and 4096).
6. **"47.8% faster TTFT for int4_mixed_ssm" — WITHDRAWN.**  
   The 512-token TTFT difference had large variance ($\text{std} = 212\text{ ms}$) and was measurement noise. At 2K and 8K context, prefill TTFT is virtually identical ($735.1\text{ ms}$ vs. $736.4\text{ ms}$ at 2K).
7. **"Fits on an 8 GB consumer GPU" — WITHDRAWN.**  
   Peak VRAM for `Falcon-H1-7B` `int4_mixed_ssm` reaches $8,080.5\text{ MB}$ at 8K context and $7,001\text{ MB}$ at 512 context, exceeding 8 GB on standard PyTorch allocators. It was not tested on physical 8 GB consumer cards.
8. **"300 GB/s HBM" — CORRECTED TO GDDR6.**  
   The NVIDIA L4 uses GDDR6 memory, not HBM. Additionally, the v1 "94.4% MBU" for `Falcon3-7B` under vLLM was inflated by prefix-cache reuse of the TTFT prompt; the corrected analytical MBU is $87.5\%$.
9. **"2.36x–2.54x vLLM speedup" — CORRECTED TO 1.8x–1.9x.**  
   With verified fused CUDA kernels active in HF eager, the baseline eager decode is $9.0\text{--}9.5\text{ tok/s}$ (rather than the unoptimized $7.0\text{ tok/s}$ in v1), resulting in a $1.8\text{--}1.9\times$ decode speedup under vLLM CUDA graphs.

### 0.2 What Replicated & New Supported Findings
- **HF Eager Reality:** In Hugging Face eager execution, `Falcon3-7B` is faster and more energy-efficient than both SSM-based models across every measured context length up to 16K ($16.43 \rightarrow 11.90\text{ tok/s}$ vs. $\sim 9.0\text{--}9.5\text{ tok/s}$). The eager deficit is host/kernel launch overhead across 44–64 layers, not inherent architecture efficiency.
- **CUDA Graph Acceleration in vLLM:** Capturing CUDA graphs in vLLM unlocks a **$1.8\text{--}1.9\times$ decode speedup** for Mamba ($9.38 \rightarrow 17.26\text{ tok/s}$ at 512; $9.51 \rightarrow 17.27\text{ tok/s}$ at 8K) and H1 ($9.02 \rightarrow 16.59\text{ tok/s}$ at 512; $8.96 \rightarrow 16.15\text{ tok/s}$ at 8K), compared to $1.07\text{--}1.17\times$ for Falcon3-7B ($16.43 \rightarrow 17.54\text{ tok/s}$ at 512; $14.19 \rightarrow 16.55\text{ tok/s}$ at 8K). This cuts total energy per token by $\sim 41\%$ (Mamba) and $\sim 39\text{--}42\%$ (H1).
- **vLLM 8K Leader:** At 8K context under vLLM, `Falcon3-Mamba-7B` is the fastest and most energy-efficient model ($17.27 \pm 0.01\text{ tok/s}$, $4.152\text{ J/tok}$), leading `Falcon3-7B` ($16.55 \pm 0.02\text{ tok/s}$, $4.348\text{ J/tok}$) by $4.4\%$ in speed and $4.5\%$ in energy.
- **Persistent State Scaling:** Analytical persistent state at 16K context is $1,792\text{ MB}$ for `Falcon3-7B`, $771\text{ MB}$ for `Falcon-H1-7B` ($2.3\times$ smaller), and strictly constant at $20\text{ MB}$ for `Falcon3-Mamba-7B`.
- **Peak VRAM Near-Parity:** Near-parity between `Falcon3-7B` and `Falcon-H1-7B` occurs around 2K context ($14,900.5\text{ MB}$ vs. $14,902.9\text{ MB}$). At 16K context, H1 peak VRAM is $1,671\text{ MB}$ lower ($17,038.4\text{ MB}$ vs. $18,709.2\text{ MB}$). Pure Mamba peak VRAM grows to $20,412.4\text{ MB}$ at 16K due to transient prefill workspace in PyTorch eager mode.
- **Quantization Trade-offs:** On `Falcon-H1-7B`, `int4_mixed_ssm` compresses weights from $14.48\text{ GB} \rightarrow 6.74\text{ GB}$ ($-53.4\%$). Compared to `int4_uniform` across 24 bilingual passages ($2,179$ scored tokens), it yields **17.4% lower KL divergence** ($0.091 \pm 0.004$ vs. $0.110 \pm 0.006$, $\sim 3.0$ combined SE) and lower $\Delta\text{PPL}$ ($+1.96 \pm 1.18\%$ vs. $+2.38 \pm 1.62\%$), but is slower and less energy-efficient at 8K context ($6.64\text{ tok/s}$, $8.162\text{ J/tok}$ vs. $6.66\text{ tok/s}$, $7.301\text{ J/tok}$). In `bitsandbytes`, NF4 slows SSM decode while accelerating `Falcon3-7B` ($14.19 \rightarrow 18.58\text{ tok/s}$).

---

## 1. Experimental Environment & Telemetry Calibration

### 1.1 Datacenter Telemetry Setup
- **Headless Datacenter Baseline:** 100% of benchmark execution runs on isolated Linux containers on **Modal Serverless (NVIDIA L4 24GB GDDR6, 300 GB/s bandwidth, 72W TDP)**.
- **Hardware Telemetry:** Direct NVML hardware cumulative energy counters (`nvmlDeviceGetTotalEnergyConsumption`) synchronized with 50 Hz (20ms interval) power polling (`vllm_energy_mfu_profiler.NVMLPowerMonitor`).
- **Driver & Frameworks:** NVIDIA driver 610.57.04, CUDA 12.4, PyTorch 2.5.1+cu124, transformers 4.57.6, mamba_ssm 2.3.1, causal_conv1d 1.7.0, flash_attn 2.8.3.post2, bitsandbytes 0.50.2, vLLM v1 (vLLM 0.32.0 in image). Fused Mamba kernels confirmed active at runtime.
- **Model Revisions:**
  - `tiiuae/Falcon3-7B-Instruct`: `1e57a0ecd176c7c139f289c60a74e57f887c3dfb`
  - `tiiuae/Falcon3-Mamba-7B-Instruct`: `79268d5c8e650ec0ec24aad2729bfc906f569580`
  - `tiiuae/Falcon-H1-7B-Instruct`: `41e72f27effbab80cd45b6e884688452253a3686`

### 1.2 Idle Power Reconciliation: Total vs. Dynamic Energy per Token
In early testing, an idle power baseline of 18.28–19.51 W was observed on initial containers. However, across our comprehensive 5-trial suite, container pre-load idle power varied from **13.5 W to 35.4 W** (and post-load idle with weights resident reached 36.1 W to 43.6 W), depending on container start state and power management transitions:
- `Falcon3-7B`: pre-load idle 13.5–16.4 W
- `Falcon3-Mamba-7B`: pre-load idle 33.4–35.4 W
- `Falcon-H1-7B`: pre-load idle 29.9–35.3 W

Because the pre-load idle floor is container-dependent, **Total Energy per Output Token (`joules_per_token_total`) is designated as the primary metric**:
$$E_{\text{total}} = \frac{E_{\text{decode}} - E_{\text{prefill}}}{N_{\text{new\_tokens}}}$$
Dynamic marginal energy ($E_{\text{dynamic}}$), which subtracts container idle floor, is tracked as a secondary internal reference only and is not used for cross-model comparisons.

---

## 2. Model Architecture & Quantization Configuration Findings

### 2.1 Branch-Aware Mixed-Precision Quantization (`int4_mixed_ssm`)
- **Concept:** In parallel hybrid architectures (`Falcon-H1`), Mamba-2 selective state-space layers update recurrent hidden states step-by-step ($h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$). Attention and SwiGLU MLP blocks are non-recurrent.
- **Skip Recipe:**
  ```python
  BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.bfloat16,
      bnb_4bit_use_double_quant=True,
      llm_int8_skip_modules=[
          "mamba",
          "in_proj",
          "x_proj",
          "dt_proj",
          "conv1d",
          "out_proj",
          "lm_head",
      ],
  )
  ```
- **Trade-off on Falcon-H1-7B:** Static weights drop from 14,477.3 MB to 6,739.7 MB (-53.4%). While it yields 17.4% lower token-level KL divergence than uniform INT4 ($0.091 \pm 0.004$ vs. $0.110 \pm 0.006$, $\sim 3.0$ combined SE), it requires 1.87 GB more memory than uniform INT4 (4,874.2 MB) and does not improve decode throughput or energy on L4 GPUs under eager bitsandbytes.

### 2.2 English vs. Arabic Tokenizer Fertility (2026-12-01, [`src/tokenizer_fertility.py`](src/tokenizer_fertility.py))
- **Prompted by:** community reply on [HF Discussion #4](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/discussions/4) (`usmanbilytica`) noting that Arabic usually tokenizes into more tokens than English.
- **Finding:** On the 24-passage quality corpus (12 EN / 12 AR), English fertility is near-identical across models, but Arabic diverges sharply:

| Tokenizer | EN tokens (6,263 chars) | AR tokens (3,303 chars) | AR chars/token |
|---|---:|---:|---:|
| `Falcon3-7B` | 1,277 | 2,498 | 1.32 |
| `Falcon3-Mamba-7B` | 1,323 | 3,212 | 1.03 |
| `Falcon-H1-7B` | 1,354 | 849 | 3.89 |

- Totals minus one BOS per passage reproduce the published `eval_tokens_count` (3,751 / 4,511 / 2,179).
- **Implication:** J/token is not a fair cross-model metric when tokenizers differ; it understates `Falcon-H1-7B`'s advantage on Arabic content (~2.9x fewer tokens than `Falcon3-7B` for the same text). Phase 2 reports energy per character alongside J/token.
- **Caveat:** 12 Arabic passages (~3.3K chars); ratios are indicative only.

### 2.3 Phase 2 E0/E1: Environment Lock & Concurrent-Sequence Capacity (2026-12-04, [`src/modal_vllm_batching.py`](src/modal_vllm_batching.py))
- **E0 (pinned `vllm==0.32.0`, same L4):** `Falcon-H1-7B` at 2K, B=1 reproduces Phase 1 (16.46 tok/s vs. 16.42; 4.35 J/tok vs. 4.39, within 2%). At B=8 on the same engine: **115.8 tok/s aggregate (7.0x) and 0.62 J/tok (7.0x lower)** at the same ~72 W, so batching gains come from throughput, not lower power. [`results/phase2/e0_smoke.json`](results/phase2/e0_smoke.json)
- **E1 (vLLM-reported max concurrent sequences, `gpu_memory_utilization=0.92`, `max_model_len = ctx + 192`):** [`results/phase2/e1_capacity.json`](results/phase2/e1_capacity.json)

| Context | `Falcon3-7B` | `Falcon-H1-7B` | `Falcon3-Mamba-7B` | H1 / Falcon3 | Predicted (H1 / Falcon3) |
|---|---:|---:|---:|---:|---|
| 2K | 22.4 | 24.3 | 308 | 1.09x | ~36 / ~26 |
| 8K | 5.45 | 10.1 | 302 | **1.86x** | ~13 / ~6 |
| 16K | 2.09 | 4.92 | 268 | **2.35x** | n/a |

- **P1 (H1 >= 1.8x Falcon3-7B at 8K) holds:** 1.86x, rising to 2.35x at 16K. At 2K the two are near-tied, as predicted.
- **H1's absolute capacity is below the analytical estimate (~24 vs. ~36 at 2K, ~10 vs. ~13 at 8K).** vLLM's hybrid allocator uses a shared page (1,568-token attention blocks; Mamba state page padded to 1.6 MB), and every sequence pins one Mamba block whatever its length. This fixed per-sequence cost dominates at short context. Falcon3-7B is ~10–15% below its estimate too (activation/CUDA-graph reserve).
- **Falcon3-Mamba-7B is never memory-bound here:** one fixed-size state block per sequence gives 268–308 concurrent sequences. In practice `max_num_seqs` (and compute) is the limit.
- **Capacity shrinks with `max_model_len` even at equal context share:** Falcon3-7B's KV pool falls from 50.1K to 34.6K tokens between the 2K and 16K engines, because `max_num_batched_tokens = max_model_len` enlarges the activation reservation. E2 must hold this setting fixed, or account for it, when comparing contexts.
- **Pitfall (vLLM 0.32, hybrid at 16K):** with `max_num_seqs=64`, `Falcon-H1-7B` fails CUDA-graph capture: *"max_num_seqs (64) exceeds available Mamba cache blocks (58)"*. Use `max_num_seqs <= 58`. A failed engine's GPU memory isn't released in-process, so retries need a fresh container (`single_use_containers=True`).
- **Pitfall (methodology):** vLLM v1 *queues* requests that don't fit instead of preempting them, so `vllm:num_preemptions` stays 0 even at 30x over capacity (64 x 16K sequences on Falcon3-7B). It can't validate capacity. E2 checks capacity by throughput saturation instead.

### 2.4 Phase 2 E2: Batch-Size Sweep (2026-12-04, revised 2026-12-05 after independent review; [`results/phase2/e2_batching.json`](results/phase2/e2_batching.json), [plot](results/plots/phase2_batching_charts.png))
- 8 jobs, 46 points, n=5 trials, 0 failures. B was set from E1 capacity, plus one point at ~2x capacity. Workload: synthetic token-ID prompts, all B requests submitted at once with identical lengths, greedy, `ignore_eos`, 128 generated tokens (127 counted), prefix caching off.
- **B=1 reproduces Phase 1 within ~1%** for all six model x context cells that overlap.
- **Two metrics, and which one you quote matters.** Decode-only J/token covers just the generation phase; prefill is excluded by subtracting a separately measured prefill-only run. End-to-end J per generated token = mean W x (prefill + decode) / generated tokens. With 2K–16K-token inputs and only 128 output tokens, prefill is 54–93% of run time, so the two tell different stories:

| Context (best B within capacity) | `Falcon3-7B` | `Falcon-H1-7B` | `Falcon3-Mamba-7B` (B=64) | H1 vs. Falcon3 |
|---|---|---|---|---|
| 2K, decode-only J/tok | 0.284 (B=22) | 0.270 (B=24) | 0.112 | 1.05x lower |
| 2K, end-to-end J/tok | **0.62** | 0.67 | 0.67 | Falcon3 8% lower |
| 8K, decode-only J/tok | 1.160 (B=5) | 0.633 (B=10) | 0.147 | **1.83x lower** |
| 8K, end-to-end J/tok | 2.51 | 2.11 | 2.08 | **1.19x lower** |
| 16K, decode-only J/tok | 2.598 (B=2) | 1.363 (B=4) | n/a | **1.91x lower** |
| 16K, end-to-end J/tok | 5.54 | 4.52 | n/a | **1.23x lower** |

  End-to-end figures use the prefill-only run's time as the prefill cost (an approximation). The end-to-end gap depends on the input:output ratio. With longer generations it moves toward the decode-only gap.
- **J/token is not independent evidence.** Board power sits at the 72 W cap at every B, so J/token ≈ 72 W / throughput (it matches to 4 decimal places). "1.84x throughput and 1.83x lower J/token" is one result, not two.
- **H1's decode advantage is capacity plus, at long context, a per-step edge.** At equal B, Falcon3-7B decodes 5–7% faster at 2K (B=8: 1.06x; B=16: 1.07x). At 8K B=4 and 16K B=2, H1 is ~6% faster (ratio 0.94).
- **Prefill is where Mamba loses.** At B=1, Mamba's prefill is ~1.4–1.5x slower than Falcon3's (806 vs. 541 ms at 2K; 3,273 vs. 2,320 ms at 8K). Its large decode-only lead disappears end-to-end (2.08 vs. 2.11 J/tok for H1 at 8K). It also scores 50% vs. 90% for H1 on the 200-item quality suite.
- **Capacity check is partial.** Past capacity, aggregate tok/s stops rising (+0–5%), which shows capacity < 2x the fit point, not the exact limit. The capacities do match vLLM's block math exactly for H1: blocks / (ceil(len/1568) + 1) = 73/3 = 24.33, 71/7 = 10.14, 59/12 = 4.92. The headline ratios are floors (10/5, 4/2) and depend on configuration: `max_model_len = ctx + 192`, `max_num_batched_tokens = max_model_len`, `gpu_memory_utilization = 0.92`, and vLLM's Mamba page padding.
- **Known measurement weakness (resolved in 2.5):** decode window = run time minus a separately measured prefill. At large B the window is small next to prefill (Mamba 8K B=64: 16.7 s vs. 218.8 s), and early sequences decode while later ones are still prefilling. This mostly affects Mamba at B >= 32; the H1/Falcon3 headline points (B <= 10) should move only a few percent (reviewer estimate, unverified). Fix: re-measure decode by differencing two decode lengths (e.g. 128 vs. 64), which cancels prefill. Until then, treat Mamba's B >= 32 decode numbers as approximate.
- Per-B standard deviations (0.1–2%) are within-container noise only; each configuration ran on one Modal L4.
- The analytical MFU/MBU at B > 1 assumes all B sequences run concurrently, so the "MBU ~50% past capacity" figure is partly circular. (The attention-FLOPs bug that used `num_kv_heads` instead of query heads is fixed; see 2.7.)

### 2.5 Phase 2 E2b: Decode Re-Measured by Length Differencing (2026-12-05, [`results/phase2/e2b_decode_diff.json`](results/phase2/e2b_decode_diff.json))
- **Method (fixes the open weakness in 2.4):** each B runs the *same* prompts with 64 and with 128 generated tokens, in alternating order. Prefill, decode piggybacked on prefill, and the staggered tail are identical in both runs. The difference is 64 decode steps at full batch B: decode tok/s = 64B / delta-t, J/token = delta-E / 64B. Energy comes from the NVML hardware energy counter. End-to-end J/token = the 128-token run's energy / 128B, measured directly (no subtraction). n=5 for Falcon3 and H1, n=3 for Mamba.
- **Falcon3-7B and H1: E2 holds.** Every within-capacity point agrees with E2 within -3% to +3%. Revised headlines at best B:

| Context | Decode J/tok F3 / H1 | Ratio | End-to-end J/tok F3 / H1 | Ratio |
|---|---|---|---|---|
| 2K | 0.277 (B=22) / 0.270 (B=24) | 1.02x | **0.600** / 0.645 | Falcon3 7% lower |
| 8K | 1.137 (B=5) / 0.628 (B=10) | **1.81x** | 2.46 / 2.13 | **1.16x** |
| 16K | 2.590 (B=2) / 1.424 (B=4) | **1.82x** | 5.40 / 4.53 | **1.19x** |

- **Mamba: E2's subtraction method under-reported large-B decode badly.** The gap grows with B: +7% at 2K B=16, +25% at 2K B=64, +62% at 8K B=64 (487 -> 790 tok/s). New Mamba decode figures:
  - *Superseded for B=128/256: 64-vs-128-token differencing is invalid above B=64; see the E2c re-measurement in §2.9.*
  - 2K: 804 tok/s at B=64, 1,199 at B=128, 1,615 ± 282 at B=256 (noisy). Decode J/token 0.090 / 0.060 / 0.046.
  - 8K: 790 tok/s, 0.091 J/tok at B=64; 1,242 ± 18 tok/s (0.058) at B=128 and 1,549 ± 27 tok/s (0.047) at B=256 (re-run 2026-12-05 as separate jobs, [`results/phase2/e2b_followup.json`](results/phase2/e2b_followup.json); the original combined job never returned).
  - The older `mamba_ext` run (prefill subtraction, B=64-256) is superseded and kept only for provenance ([`results/phase2/e2_mamba_ext.json`](results/phase2/e2_mamba_ext.json)).
- **End-to-end, Mamba's decode lead mostly disappears:** 2K 0.620 J/tok (B=256) vs. 0.600 for Falcon3; 8K 2.14 (B=64) and 2.04 (B=256) vs. 2.13 for H1 and 2.46 for Falcon3. Prefill dominates at 2K–8K inputs with 128 outputs. Mamba's quality gap (50% vs. 90%) still applies.
- **Capacity confirmed exactly with capacity+1 points.** Throughput drops sharply when one more request than fits is submitted: H1 8K B=11 72 tok/s vs. 115 at B=10; Falcon3 8K B=6 43 vs. 63; H1 16K B=5 36 vs. 51; Falcon3 16K B=3 22 vs. 28; H1 2K B=25 169 vs. 266.
  - **Exception: Falcon3-7B at 2K fits 23, not 22.** B=23 gives 265 tok/s vs. 257 at B=22. vLLM's 22.4 is computed at `max_model_len` (2,240 tokens), but the sequences only reach 2,176 (50,080 / 2,176 = 23.0), as the reviewer predicted. Using 23, the 2K decode comparison is 0.272 (F3) vs. 0.270 (H1), still a tie.
- **Board power during decode is 70.8–73.0 W at every point** (hardware counter), confirming J/token ≈ 72 W / throughput.

### 2.6 Phase 2 E3: Same Content in Arabic and English (2026-12-05, [`results/phase2/e3_content_matched.json`](results/phase2/e3_content_matched.json), [plot](results/plots/phase2_e3_arabic_english.png))
- **Setup:** FLORES+ parallel sentences ([`data/parallel_prompts/manifest.json`](data/parallel_prompts/manifest.json) holds IDs and counts only; the text isn't redistributed, per the dataset's terms). Two groups: 20 documents of ~4K Arabic characters and 12 of ~16K. The English documents use exactly the same sentences.
- **Run:** each group is submitted to vLLM all at once with a same-language "summarize" instruction, 128-token greedy outputs, `ignore_eos`, n=3. Energy comes from the NVML hardware counter. Prefill is measured with a `max_tokens=1` run; decode by 128-vs-64 differencing.

| Workload (energy per document, J) | `Falcon3-7B` | `Falcon-H1-7B` | `Falcon3-Mamba-7B` | Falcon3 / H1 |
|---|---:|---:|---:|---:|
| English, ~4K | **52** | 61 | 71 | 0.86x |
| Arabic, ~4K | 125 | **64** | 182 | **2.0x** |
| English, ~16K | 179 | **149** | 173 | 1.2x |
| Arabic, ~16K | 502 | **166** | 586 | **3.0x** |

- **Throughput on the Arabic ~16K group:** H1 serves **1,561 documents/hour vs. 514 for Falcon3-7B (3.0x) and 440 for Mamba.** English ~16K is close: 1,739 / 1,447 / 1,493.
- **Arabic penalty within each model** (Arabic vs. English J/doc, same content):
  - H1: 1.05x (~4K) and 1.12x (~16K)
  - Falcon3-7B: 2.4x and 2.8x
  - Mamba: 2.6x and 3.4x
- **Two mechanisms compound:**
  1. **Tokenizer.** Arabic takes 12,487 tokens per ~16K document on Falcon3-7B and 16,350 on Mamba, vs. 4,636 on H1 (3.5 chars/token, close to English's 4.6). This repeats the corpus result in 2.2 at 12x the text volume.
  2. **State.** Falcon3-7B's long Arabic prompts fit only ~2–3 at a time (E1), so the 12 documents queue. H1's shorter token sequences plus its smaller state let more run concurrently.
- **Mamba's constant-size state doesn't save it on Arabic:** its tokenizer is the least efficient (0.98 chars/token), and its prefill is the slowest per token (E2), so it pays most for long Arabic prompts.
- **Caveats:**
  - One workload shape: a batch of documents summarized into 128 tokens. Prefill-heavy by design, which suits RAG and summarization.
  - Generated summaries are not quality-scored here, and their language isn't enforced (scored separately in §2.8).
  - "Decode J/char" (in the JSON) mixes decoding with queueing whenever a group exceeds a model's capacity, so it isn't a pure per-step figure. Energy per document and documents per hour are the clean metrics.
  - n=3, single container per configuration.
  - FLORES+ is news, travel and children's-encyclopedia text in Modern Standard Arabic; dialectal Arabic may tokenize differently.
- **P3 (content-matched Arabic widens H1's advantage by ~the token ratio) holds:** the Falcon3/H1 energy ratio goes from 1.2x (English ~16K) to 3.0x (Arabic ~16K).

### 2.7 Phase 2 E4: Online FP8 and an Eager Profiler Control (2026-12-05, [`results/phase2/e4_fp8.json`](results/phase2/e4_fp8.json), [`results/phase2/e4_eager_profiler_analysis.json`](results/phase2/e4_eager_profiler_analysis.json), [plot](results/plots/phase2_e4_fp8_profiler.png))
- **FP8 setup:** vLLM 0.32.0 online `fp8_per_tensor` (W8A8, static per-tensor weight scales), 8K context, one engine per (model, variant). Per engine: weights loaded, vLLM-reported capacity, a parameter census by dtype, perplexity on the Phase 1 24-passage corpus (vLLM `prompt_logprobs`, same 1,024-token truncation), and decode-length-differenced throughput/J at B=1 and B=min(capacity, 64), n=3.
- **Method check:** vLLM BF16 perplexity reproduces Phase 1's HF numbers within 0.5% (Falcon3 14.49 vs 14.43; H1 37.85 vs 37.77; Mamba 6.488 vs 6.494).

| 8K, one L4 | Weights GiB | Capacity | B=1 tok/s | Decode J/tok at capacity | End-to-end J/tok | PPL vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| Falcon3-7B BF16 | 13.93 | 5.5 | 16.5 | 1.099 (B=5) | 2.46 | — |
| Falcon3-7B FP8 | 7.75 | 12.0 | 26.9 | 0.486 (B=12) | **1.51** | −0.80% |
| Falcon-H1-7B BF16 | 14.23 | 10.1 | 16.1 | 0.626 (B=10) | 2.13 | — |
| Falcon-H1-7B FP8 (all linears) | 8.06 | 23.0 | 26.1 | 0.369 (B=23) | 1.57 | +2.05% |
| Falcon-H1-7B FP8, Mamba mixer BF16 | 9.14 | 20.9 | 23.1 | **0.308** (B=20) | 1.52 | +1.31% |
| Falcon3-Mamba-7B BF16 | 13.56 | 267 | 17.3 | 0.087 (B=64) | 2.06 | — |

- **FP8 helps Falcon3-7B more than H1, and erases H1's end-to-end lead at 8K.** Both models roughly halve their weights and gain 2.2–2.3x capacity. End-to-end (8K in, 128 out) Falcon3 FP8 reaches 1.51 J/tok vs 1.52–1.57 for H1 FP8: a tie, where BF16 had H1 1.16x lower. H1 keeps a 1.6x lower *decode* J/token (0.308 vs 0.486) and ~1.7–1.9x the capacity, so its lead returns as outputs get longer.
- **Keeping H1's Mamba-2 mixer in BF16 costs 1.08 GiB and buys back about half the perplexity drift:** +1.31% vs +2.05% (per-passage paired difference 1.00 ± 0.54 points, ~1.9 SE, keep-SSM better on 14/24 passages: suggestive, not conclusive). Its decode was also *faster* at capacity (233 vs 195 tok/s, though at B=20 vs 23); per-tensor FP8 GEMMs on the Mamba projections don't pay off at this size. This mirrors Phase 1's NF4 result (branch-aware precision lowers distortion), now with a fused kernel path where it does not cost speed.
- **vLLM's online FP8 does nothing to Falcon3-Mamba-7B:** "Quantizing 0 layers"; weights, capacity, PPL and throughput are identical to BF16. The pure-SSM model has no FP8 path in vLLM 0.32 without a pre-quantized checkpoint.
- **Pitfall:** vLLM's Falcon-H1 names its SSM linears `model.layers.{i}.mixer.in_proj/out_proj` and its attention `model.layers.{i}.qkv_proj/o_proj`; nothing contains "mamba". The first "keep Mamba" run used `ignore=["*mamba*"]`, matched nothing, and was a repeat of uniform FP8 (kept as `fp8_keep_mamba` for provenance; its B=23 throughput, 178 vs 195 tok/s, gives a ~9% container-to-container spread at large B). Always check the "Quantizing N layers" log line and a dtype census.
- **Eager profiler control (closes the Phase 1 causal gap).** `torch.profiler` on the exact Phase 1 HF stack (torch 2.5.1, transformers 4.57.6, mamba_ssm 2.3.1, causal_conv1d 1.7.0), 2K context, B=1, 32 decode steps:

| HF eager, 2K, B=1 | ms/token (unprofiled) | GPU busy ms/token | GPU idle | Kernels/token | Median kernel |
|---|---:|---:|---:|---:|---:|
| Falcon3-7B | 64.4 | 61.1 | 5% | 1,206 | 2.8 µs |
| Falcon-H1-7B | 142.3 | 63.9 | **55%** | 3,056 | 1.7 µs |
| Falcon3-Mamba-7B | 143.3 | 59.2 | **59%** | 2,795 | 1.6 µs |

  The SSM models' GPU work per token (59–64 ms) is the same as Falcon3's and close to their vLLM CUDA-graph TPOT (58–61 ms); the rest of each step the GPU waits for the host to issue ~2,800–3,100 tiny kernels (~46–52 µs of host time per launch). This *directly* shows the eager gap is launch/dispatch overhead, not bandwidth.
  - Caveat: this container's eager SSM decode (7.0 tok/s) is slower than Phase 1's (9.0–9.5) while Falcon3 matches (15.5 vs 15.9). A host-bound workload depends on the host CPU, which is itself consistent with the finding; but it means the 55–59% idle share is specific to this host.
  - The in-container summary (`e4_eager_profiler.json`) counted the `fwd_step` annotation as a GPU kernel; [`src/analyze_eager_traces.py`](src/analyze_eager_traces.py) recomputes from the raw traces and supersedes it.
- **E2b repeat in a fresh container:** Falcon3 8K B=5 decode 1.141 vs 1.137 J/tok, H1 8K B=10 0.638 vs 0.628; end-to-end 2.48 / 2.15 vs 2.46 / 2.13. The E4 BF16 engines give a third repeat (1.099 / 0.626). The 8K decode ratio is 1.76–1.81x across three containers.
- **MFU fix:** attention FLOPs now count query heads (`src/vllm_energy_mfu_profiler.py`); stored MFU values recomputed with [`src/recompute_mfu.py`](src/recompute_mfu.py) (B=1 MFU 0.11–0.24%). The HF-roofline profile for H1 also used 4 KV heads instead of the config's 2; H1 eager MBU at 8K becomes 46.7% (was 47.9%).

### 2.8 Phase 2b Follow-ups (2026-12-06, [`results/phase2/phase2b_summary.json`](results/phase2/phase2b_summary.json) via [`src/analyze_phase2b.py`](src/analyze_phase2b.py), [TPOT plot](results/plots/phase2_throughput_vs_tpot.png))
- **Throughput vs per-user latency (E2/E2b data, no new run).** Within each model's capacity, per-sequence TPOT only rises from ~60 to ~90 ms as B grows. For Falcon3-7B and H1 the binding limit on one L4 is capacity (KV/state memory), not a TPOT target: both stay under a 100 ms SLO up to capacity at 2K–16K. Mamba reaches B=256 at 8K before TPOT passes ~165 ms.
- **Capacity sensitivity** (`e1b_capacity_sensitivity.json`): vLLM-reported max concurrency at `gpu_memory_utilization` 0.90 / 0.92 (E1) / 0.94. Absolute capacity moves ~±10–20% per 0.02, but H1/Falcon3 is stable: 1.07 / 1.09 / 1.10x at 2K, 1.87 / 1.86 / 1.87x at 8K, 2.35 / 2.35 / 2.32x at 16K. The E1 ratio is not an artifact of the 0.92 setting.
- **H1 TTFT re-run** (`h1_ttft_rerun.json`; Phase 1 function, n=5, per-trial TTFT now recorded): the first trial at each new context length is a cold-shape spike (677 ms at 512, 1,762 ms at 4096); the remaining four trials are tight. Warm TTFT: **194.6 ± 5.6 ms at 512** (Phase 1 reported 258.2 ± 175.4) and **1,573.5 ± 7.3 ms at 4096** (Phase 1: 1,593.0 ± 101.3). The spread was warmup, not noise in steady state. An earlier re-run without per-trial logging (`h1_ttft_rerun_run1.json`) reproduced the same mean ± std pattern (298 ± 210, 1,667 ± 97). Only TTFT is used from these runs: this host decoded slower than Phase 1 (6.9 vs 9.0 tok/s).
- **Official TII 4-bit checkpoints** (`e4b_int4.json`; same protocol as E4, 8K):

| 8K, one L4 | Weights GiB | Capacity | B=1 tok/s | Decode J/tok at capacity | End-to-end J/tok | PPL vs vLLM BF16 |
|---|---:|---:|---:|---:|---:|---:|
| Falcon3-7B BF16 | 13.93 | 5.5 | 16.5 | 1.099 (B=5) | 2.46 | — |
| Falcon3-7B FP8 (online) | 7.75 | 12.0 | 26.9 | 0.486 (B=12) | 1.51 | −0.80% |
| Falcon3-7B GPTQ-Int4 | 4.74 | 15.7 | 46.3 | 0.365 (B=15) | 1.95 | +5.57% |
| Falcon3-7B AWQ (4-bit) | 4.76 | 15.7 | 46.2 | 0.348 (B=15) | 1.94 | +5.32% |
| Falcon-H1-7B FP8, mixer BF16 | 9.14 | 20.9 | 23.1 | 0.308 (B=20) | 1.52 | +1.31% |

  - 4-bit nearly triples Falcon3's B=1 speed and capacity, and its decode energy at capacity (0.35–0.37 J) reaches H1-FP8 territory, but at 2.6–4.3x the perplexity cost of H1 FP8 (+5.3–5.6% vs +1.3–2.1%). End-to-end J/tok is *worse* than FP8 (1.94 vs 1.51). The end-to-end run (8K in, 128 out) is prefill-dominated, so this implies more energy per prefilled token with the 4-bit kernels, consistent with weight-only 4-bit GEMMs (dequantize, then BF16 math) being less efficient than FP8 W8A8 tensor-core GEMMs on large prefill batches. Prefill time was not logged separately, so this is an inference.
  - **TII's Falcon-H1-7B GPTQ checkpoints cannot be served on current vLLM.** Both `-GPTQ-Int4` and `-GPTQ-Int8` use `desc_act=True` (act-order), which vLLM 0.32 refuses ("no longer supported"). The Int4 config also declares `max_position_embeddings=8192` (base: 262,144, same `rope_theta`), which blocks an 8K+ run until overridden. Not worked around: disabling act-order would mis-map the weights, and an older vLLM would break comparability. No official AWQ exists for H1 and none of any kind for Falcon3-Mamba (GGUF only). This is a practical deployment gap for H1 worth flagging to TII; a self-quantized Mamba-protected 4-bit H1 is left as a separate phase.
- **Summary quality (E3b)** (`e3b_summary_scores.json`; generated text kept private). Each model summarized all 64 E3 documents (32 Arabic, 32 English; ~4K and ~16K chars; the same content in both languages) with its chat template, greedy, `repetition_penalty=1.05`, max 384 new tokens, prompt asking for a summary in the document's language. Judge: `Qwen2.5-72B-Instruct-AWQ`, document + summary, four 1–5 criteria, JSON reply (192/192 parsed). Mean ± SE, n=32 per cell:

| Model | Lang | Faithfulness | Coverage | Fluency | Language | Hit 384-token cap | Arabic-script share |
|---|---|---:|---:|---:|---:|---:|---:|
| Falcon3-7B | EN | 4.00±0.18 | 3.12±0.18 | 5.00±0.00 | 5.00 | 19% | — |
| Falcon3-7B | AR | 3.03±0.29 | 1.34±0.10 | 4.06±0.27 | 4.62 | 28% | 1.00 |
| Falcon-H1-7B | EN | 4.38±0.09 | 3.50±0.12 | 4.97±0.03 | 5.00 | 53% | — |
| Falcon-H1-7B | AR | 3.56±0.16 | 2.75±0.12 | 3.69±0.20 | 3.44±0.25 | 97% | 0.81 |
| Falcon3-Mamba-7B | EN | 1.62±0.14 | 1.53±0.12 | 3.06±0.19 | 4.75 | 75% | — |
| Falcon3-Mamba-7B | AR | 1.19±0.07 | 1.09±0.05 | 2.28±0.11 | 4.91 | 97% | 1.00 |

  - **On identical content, every model summarizes Arabic worse than English.** Coverage drops 3.50→2.75 (H1), 3.12→1.34 (Falcon3), 1.53→1.09 (Mamba).
  - **H1 is the best Arabic summarizer of the three** (highest faithfulness and coverage), but 11 of its 32 Arabic summaries drift into English part-way (Arabic-script share < 0.8), which drives its low language score. Falcon3's Arabic summaries stay in Arabic but mostly restate the opening paragraph and stop (coverage 1.34).
  - **Falcon3-Mamba-7B does not produce usable summaries of these long multi-topic documents in either language** (faithfulness 1.6 EN, 1.2 AR; frequent repetition loops). Its lowest J/token in E2/E3 does not come with usable output on this task, so per-token energy alone overstates it here.
  - Caveats: one LLM judge, no human validation; FLORES+ documents are concatenations of unrelated sentences, so "coverage" of a ~16K-char document within 384 tokens is inherently hard; truncation at 384 tokens affects H1 and Mamba most (the judge was not told about the cap); greedy decoding, single prompt.

### 2.9 Corrections After the Pre-Submission Review (2026-12-06)
An independent review of the paper and docs checked ~60 numbers against the JSON (Phase 1 all match) and found these errors. They are corrected in the paper, README, RESULTS and dataset card; the entries above are kept as written at the time.
- **Mamba B=128/256 decode (§2.5, §2.8) was a measurement artefact.** With `max_num_batched_tokens = max_model_len`, vLLM prefills about one prompt per step, so in the 128-token run early requests generate extra tokens during later prompts' prefill. 64-vs-128 differencing isolates full-batch decode only while B ≤ 64. At 8K B=256 the 64-token difference was only 10.6 s of a 932 s run. Re-measured with 448-vs-320 tokens (E2c, `e2c_mamba_long_decode.json`): 2K 1,245 / 1,579 tok/s at B=128/256 (0.058 / 0.046 J/tok); 8K 1,267 / 1,502 tok/s (0.057 / 0.048 J/tok). The "159–165 ms TPOT at B=256" in §2.8 is replaced by 162–170 ms. In practice the old values were within 4% of these (e.g. 8K B=256: 1,549 vs 1,502 tok/s, 0.047 vs 0.048 J/tok), so the bias was small; the method fix still matters for the record. B ≤ 64 and all end-to-end values are unaffected.
- **H1's "1.81x lower decode energy" is a batch-size effect.** At equal B the two attention models are within 0–7% (8K B=4: 1.286 vs 1.252; 16K B=2: 2.590 vs 2.432; 2K B=16: Falcon3 4% lower). Summaries now say "filling the capacity (B=10 vs 5) lowers decode energy 1.81x".
- **"Capacity confirmed exactly" (§2.5) is wrong at 2K:** Falcon3 fits 23 (vLLM sizes capacity at N+192, the run uses N+128). 8K/16K and H1 2K are confirmed (21–37% drops).
- **FP8 keep-SSM is not free:** 11% slower at B=1 (23.1 vs 26.1 tok/s). Drift falls by about a third (not half). H1's FP8 decode advantage is 1.3–1.6x, not 1.6x.
- **Summary quality is confounded by the token cap:** 384 tokens is ~490 Arabic characters for Falcon3 and ~380 for Mamba vs ~1,800 English; H1 hit the cap in 97% of Arabic vs 53% of English summaries. H1 leads clearly only on Arabic coverage; its faithfulness lead is within ~1.6 SE, and Falcon3 is higher on Arabic fluency/language.
- **TPOT is steady-state only:** with all requests submitted at once, stalls of about one prompt's prefill per later request (0.5–5.6 s per prompt at 2K–16K, E2 B=1) are not captured.
- **vLLM `max_num_seqs` guideline was stale:** on vLLM 0.32 the issue is H1 at 16K (Mamba cache has 58 blocks); Mamba ran fine at 256.
- **Units:** Phase 1 memory is MiB (code divides by 1024²); "GB" labels were wrong.
- **Smaller numbers:** bitsandbytes SSM slowdown 23–26%; vLLM energy drop 39–42%; MBU 82.0 → 66.6% from 512 to 16K; MFU 0.11–0.24%; post-load idle up to 44.4 W; Falcon3 weights 14,220.3 MiB; Arabic token ratio 2.7x on FLORES+ (2.9x on the 24-passage corpus).
- **Statistics softened:** KL "≈3 combined SE" used token-level unpaired SEs (now "lower on average"); accuracy shifts are up to ~1.7 SE, not 1–1.5; the ΔPPL difference is not significant.
- **Profiler idle share is host-dependent:** ~40–45% at Phase 1's step time, vs 55–59% on the profiling host.
- **Paper:** retitled ("Where Does the Hybrid Pay Off? …"), new abstract, research questions and contributions, expanded related work, data/licenses statement; the unverified IEEE P1959/P1960 citation and the TODO comments were removed.

---

## 3. Historical Telemetry Logs (v1, Superseded)

> [!WARNING]
> **v1, superseded — see [`results/RESULTS.md`](results/RESULTS.md) for authoritative v2 numbers (5-trial re-run).**
> The tables below are preserved for historical record from the initial 2-trial exploration.

### 3.1 Historical 7B BF16 Crossover Sweep (v1, Superseded)

> [!NOTE]
> Superseded by Section 1 of `results/RESULTS.md`. In v2 (5 trials), Falcon3-7B decode is 16.43 $\rightarrow$ 11.90 tok/s, Falcon3-Mamba-7B is 9.38 $\rightarrow$ 9.41 tok/s, and Falcon-H1-7B is 9.02 $\rightarrow$ 9.03 tok/s.

| Architecture (`model_id`) | Static Weights (MB) | Context | TTFT (ms) | Decode (`tok/s`) | Peak VRAM (MB) | KV / State Growth (MB) | Energy (`J/tok`) | Eval PPL | Zero-Shot Task Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure Transformer (7B) (`Falcon3-7B`) | 14220.3 | 512 | 144.5 | 16.2 | 14456.9 | +236.5 | 4.4199 | 17.53 | 80% |
| Pure Transformer (7B) (`Falcon3-7B`) | 14220.3 | 2048 | 531.9 | 15.7 | 14864.9 | +644.6 | 4.5352 | 17.53 | 80% |
| Pure Transformer (7B) (`Falcon3-7B`) | 14220.3 | 4096 | 1172.7 | 15.0 | 15409.1 | +1188.7 | 4.7639 | 17.53 | 80% |
| Pure Transformer (7B) (`Falcon3-7B`) | 14220.3 | 8192 | 2466.9 | 14.1 | 16497.3 | +2276.9 | 5.0723 | 17.53 | 80% |
| Pure Transformer (7B) (`Falcon3-7B`) | 14220.3 | 16384 | 5373.3 | 11.8 | 18673.7 | +4453.4 | 6.0419 | 17.53 | 80% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 13896.7 | 512 | 252.9 | 7.0 | 14218.8 | +322.1 | 7.2381 | 8.94 | 80% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 13896.7 | 2048 | 800.0 | 6.8 | 14814.3 | +917.7 | 7.5640 | 8.94 | 80% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 13896.7 | 4096 | 1683.0 | 6.9 | 15608.4 | +1711.8 | 7.6713 | 8.94 | 80% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 13896.7 | 8192 | 3367.4 | 6.9 | 17196.6 | +3299.9 | 7.9367 | 8.94 | 80% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 13896.7 | 16384 | 6698.7 | 6.9 | 20372.9 | +6476.2 | 8.2630 | 8.94 | 80% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 14477.3 | 512 | 407.3 | 7.0 | 14640.3 | +163.1 | 7.4812 | 33.23 | 100% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 14477.3 | 2048 | 647.3 | 7.0 | 14869.2 | +391.9 | 7.7721 | 33.23 | 100% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 14477.3 | 4096 | 1597.7 | 7.1 | 15174.2 | +697.0 | 7.8917 | 33.23 | 100% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 14477.3 | 8192 | 3123.7 | 7.0 | 15784.4 | +1307.2 | 8.3321 | 33.23 | 100% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 14477.3 | 16384 | 6609.2 | 6.9 | 17004.8 | +2527.6 | 8.9602 | 33.23 | 100% |

### 3.2 Historical 7B Quantization Ablation (v1, Superseded)

> [!NOTE]
> Superseded by Section 2 of `results/RESULTS.md`. In v2 (5 trials, 200-item probe), no catastrophic accuracy collapse occurs; probe accuracy shifts are at most ~1.7 SE across all models.

| Architecture (`model_id`) | Precision | Static Weights (MB) | Eval PPL ($\Delta\%$) | Logit KL vs BF16 | Top-1 Agree | Task Acc (v1 5-item) | Decode @ 8K | Energy @ 8K |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure Transformer (7B) (`Falcon3-7B`) | bf16 | 14220.3 | 17.53 (+0.0%) | 0.0000 | 100.0% | 80% | 14.1 | 5.0723 |
| Pure Transformer (7B) (`Falcon3-7B`) | int4_uniform | 4808.4 | 17.63 (+0.57%) | 0.1729 | 82.4% | 80% | 17.9 | 3.9659 |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | bf16 | 13896.7 | 8.94 (+0.0%) | 0.0000 | 100.0% | 80% | 6.9 | 7.9367 |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | int4_uniform | 4359.0 | 9.14 (+2.25%) | 0.0764 | 88.7% | 40% | 6.9 | 7.3498 |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | int4_mixed_ssm | 13880.7 | 8.92 (-0.17%) | 0.0056 | 98.0% | 80% | 7.0 | 8.6823 |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | bf16 | 14477.3 | 33.23 (+0.0%) | 0.0000 | 100.0% | 100% | 7.0 | 8.3321 |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | int4_uniform | 4874.2 | 33.94 (+2.13%) | 0.0981 | 86.1% | 100% | 6.0 | 8.5504 |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | int4_mixed_ssm | 6739.7 | 33.71 (+1.42%) | 0.0829 | 87.3% | 100% | 6.5 | 8.3616 |

### 3.3 Historical vLLM vs HF Eager Study (v1, Superseded)

> [!NOTE]
> Superseded by Section 3 of `results/RESULTS.md`. In v2, vLLM speedup is 1.8–1.9× for Mamba/H1; Falcon3-Mamba-7B leads at 8K while Falcon-H1-7B trails Falcon3-7B by ~2.4%. Analytical MBU is 87.5% for Falcon3, 84.2% for Mamba, and 84.5% for H1.

| Architecture (`model_id`) | Context | Engine | TTFT (ms) | Decode (`tok/s`) | Total Energy (`J/tok`) | Dynamic Energy (`J/tok`) | Achieved BW (`GB/s`) | MBU (`%`) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure Transformer (7B) (`Falcon3-7B`) | 512 | hf_eager | 144.5 | 16.20 | 4.4199 | 3.4091 | 245.6 | 81.9% |
| Pure Transformer (7B) (`Falcon3-7B`) | 512 | vllm_cudagraph | 153.7 | 17.73 | 3.9989 | 2.9538 | 265.5 | 88.5% |
| Pure Transformer (7B) (`Falcon3-7B`) | 2048 | hf_eager | 531.9 | 15.68 | 4.5352 | 3.5121 | 244.4 | 81.5% |
| Pure Transformer (7B) (`Falcon3-7B`) | 2048 | vllm_cudagraph | 406.4 | 18.16 | 3.9460 | 2.9258 | 275.2 | 91.7% |
| Pure Transformer (7B) (`Falcon3-7B`) | 8192 | hf_eager | 2466.9 | 14.08 | 5.0723 | 3.9233 | 243.6 | 81.2% |
| Pure Transformer (7B) (`Falcon3-7B`) | 8192 | vllm_cudagraph | 1774.0 | 16.37 | 4.3848 | 3.2530 | 283.2 | 94.4% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 512 | hf_eager | 252.9 | 6.97 | 7.2381 | 2.8185 | 103.9 | 34.6% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 512 | vllm_cudagraph | 242.8 | 17.29 | 4.1135 | 2.1241 | 252.5 | 84.2% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 2048 | hf_eager | 800.0 | 6.84 | 7.5640 | 3.0598 | 106.2 | 35.4% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 2048 | vllm_cudagraph | 837.8 | 17.26 | 4.1805 | 2.1878 | 252.1 | 84.0% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 8192 | hf_eager | 3367.4 | 6.93 | 7.9367 | 3.4942 | 125.0 | 41.6% |
| Pure SSM / Mamba (7B) (`Falcon3-Mamba-7B`) | 8192 | vllm_cudagraph | 3391.7 | 17.30 | 4.1719 | 2.1834 | 252.6 | 84.2% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 512 | hf_eager | 407.3 | 7.02 | 7.4812 | 3.1718 | 107.8 | 35.9% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 512 | vllm_cudagraph | 170.2 | 16.59 | 4.2875 | 2.2860 | 254.6 | 84.8% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 2048 | hf_eager | 647.3 | 6.96 | 7.7721 | 3.4478 | 108.5 | 36.2% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 2048 | vllm_cudagraph | 730.6 | 17.68 | 4.0790 | 2.2010 | 272.5 | 90.8% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 8192 | hf_eager | 3123.7 | 6.96 | 8.3321 | 4.0081 | 115.2 | 38.4% |
| Parallel Hybrid (7B) (`Falcon-H1-7B`) | 8192 | vllm_cudagraph | 2141.8 | 16.51 | 4.3670 | 2.3564 | 273.3 | 91.1% |

---

## 4. Infrastructure, CUDA Kernels & Pitfalls Solved (Reproducibility Notes)

### 4.1 Reference PyTorch Fallback vs. Fused Mamba-2 CUDA Kernels (`mamba_ssm` & `causal_conv1d`)
- **Finding:** Without compiled `mamba_ssm` and `causal_conv1d` C++/CUDA extensions, Hugging Face `transformers` falls back to reference PyTorch loops (`causal_conv1d_fn`, `mamba_chunk_scan_combined`, `selective_state_update`), inflating dynamic scan memory by **3×** (`+353.0 MB` vs. `+115.8 MB` on `Falcon-H1-1.5B` at `ctx=512`).
- **ABI & Version Pitfalls Discovered During Container Build:**
  1. When building `causal-conv1d>=1.5.0` and `mamba-ssm>=2.2.4` via `pip install --no-build-isolation` on `nvidia/cuda:12.4.1-devel-ubuntu22.04`, `mamba-ssm`'s unpinned `torch` dependency caused `pip` to upgrade `torch` from `2.5.1` to `2.14.1` *after* compiling the `.so` wheels against `torch 2.5.1`.
  2. Furthermore, `transformers>=5.0.0` enforces `PyTorch >= 2.6` at import time.
- **Exact Working Container Recipe:** Pin `"torch==2.5.1"` across all `pip_install` layers and pin `"transformers>=4.51.0,<5.0.0"` (`transformers 4.57.6`) + `"huggingface_hub>=0.27.0,<1.0.0"`. This activates `The fast path for FalconH1 will be used when running the model on a GPU` with zero ABI or import errors.

### 4.2 Hugging Face Xet Background Logger vs. Modal Volume Reload
- **Finding:** `huggingface_hub` v1.3+ uses the Rust Xet transfer engine (`hf-xet`), which keeps an open background log file handle inside `$HF_HOME/xet/logs/xet_*.log`. When a warm Modal GPU container calls `volume.reload()`, Modal throws `ConflictError: there are open files preventing the operation`.
- **Fix:** Set `"HF_XET_LOG_DIR": "/tmp/hf_xet_logs"` in the container environment so Xet writes logs to container-local `/tmp` rather than the mounted network volume `/cache/hf`, and wrap `volume.reload()` in a `try/except RuntimeError` guard for reused containers.

### 4.3 BPE Tokenizer Space Cleanup Warning in `transformers>=5.x`
- **Finding:** `Falcon3` uses a `TokenizersBackend` BPE tokenizer where `clean_up_tokenization_spaces=True` emits a warning about stripping spaces before punctuation.
- **Fix:** Pass `clean_up_tokenization_spaces=False` during `tokenizer.decode()` in deterministic task evaluations.

### 4.4 Local ISP DNS Fallback for Modal gRPC (`src/run_modal_cli.py`)
- **Finding:** Intermittent local router/ISP DNS timeouts (`[Errno 11001] getaddrinfo failed` for `api.modal.com`) can interrupt long-running `modal run` sessions from Windows.
- **Fix:** Created [`src/run_modal_cli.py`](src/run_modal_cli.py) which patches `socket.getaddrinfo` to automatically resolve `*.modal.com` via Cloudflare DNS (`1.1.1.1`) whenever the local Windows DNS resolver fails.

### 4.5 vLLM v1 Mamba State Block Pre-Allocation & FlashInfer CUDA 12.4 JIT Fixes (`src/modal_vllm_benchmark.py`)
- **Finding 1 (`max_num_seqs` OOM on 24 GB GPUs for Mamba/Hybrid models):** In `vLLM` v1, `max_num_seqs` defaults to `256`. During `profile_cudagraph_memory`, `_init_minimal_kv_cache_for_profiling` pre-allocates `max_num_seqs` concurrent Mamba recurrent state blocks (`256` blocks $\approx$ `16.84 GiB` on `Falcon-H1-7B`), causing an immediate OOM on 24 GB L4 GPUs alongside the `14.68 GiB` model weights (or raising `ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (244)` on `Falcon3-Mamba-7B`).
- **Fix 1:** Explicitly set `max_num_seqs=8` (or `16` for small-batch serving) and `gpu_memory_utilization=0.92` when initializing `LLM(...)` on 24 GB GPUs. This reduces Mamba state pre-allocation from `16.84 GiB` to `<0.6 GiB`.
- **Finding 2 (`flashinfer` JIT `--compress-mode=size` on CUDA 12.4):** `flashinfer>=0.7.0` passes `--compress-mode=size` (a CUDA 12.8+ `nvcc` flag) when JIT-compiling its top-k/top-p sampling kernel, failing with `nvcc fatal: Unknown option '--compress-mode=size'` on CUDA 12.4 images.
- **Fix 2:** Strip `--compress-mode=size` from `/usr/local/lib/python3.11/site-packages/flashinfer/jit/*.py` during image build and set `"VLLM_USE_FLASHINFER_SAMPLER": "0"`.

---

## 5. Roadmap Status
- [x] **Milestone 1:** Verify isolated Modal L4 NVML telemetry, persistent volume caching, and evaluation-quality delta suite (`PPL`, `KL_vs_BF16`, `Top1_Agree`, `TaskAcc`) on 1B/1.5B smoke models.
- [x] **Milestone 2:** Lock `torch==2.5.1` ABI + `transformers<5.0.0` during `mamba-ssm` / `causal-conv1d` wheel installation and record the exact **Fused CUDA Kernel vs. PyTorch Reference Speedup & VRAM Reduction** on `Falcon-H1`.
- [x] **Milestone 3:** Execute full 7B 3-Architecture Crossover Sweep (`Falcon3-7B-Instruct` vs. `Falcon3-Mamba-7B-Instruct` vs. `Falcon-H1-7B-Instruct`) across context lengths `512` to `16,384` ($n=5$ trials, `results/benchmark_crossover.json`).
- [x] **Milestone 4:** Execute 7B Quantization Ablation (`bf16` vs. `int4_uniform` vs. `int4_mixed_ssm`) via `--mode quant-ablation` ($n=5$ trials, `results/benchmark_quant-ablation.json`).
- [x] **Milestone 5:** Package and release the **Energy & MFU/MBU Instrumentation for vLLM** ([`src/vllm_energy_mfu_profiler.py`](src/vllm_energy_mfu_profiler.py), [`src/modal_vllm_benchmark.py`](src/modal_vllm_benchmark.py), [`src/recompute_hf_roofline.py`](src/recompute_hf_roofline.py), [`results/benchmark_vllm_mfu.json`](results/benchmark_vllm_mfu.json), and [`results/plots/benchmark_vllm_mfu_charts.png`](results/plots/benchmark_vllm_mfu_charts.png)).
- [x] **Milestone 6:** v2 5-trial re-run after external review; consolidate single source of truth in `results/RESULTS.md`.
- [x] **Milestone 7 (Outreach, 2026-12-01):** Replied to the community comment on [HF Discussion #4](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/discussions/4) with the EN/AR tokenizer-fertility result (Section 2.2); LinkedIn posts scheduled (Arabic SFT project: 2026-12-08; Falcon benchmark: 2026-12-16).

### Phase 2 (Next) · full plan: [`PHASE2_PLAN.md`](PHASE2_PLAN.md)
- [x] **E0 environment lock + smoke (2026-12-04):** `vllm==0.32.0` pinned; B=1 reproduces Phase 1 within 2% (Section 2.3).
- [x] **E2 batch sweep (2026-12-04, revised 2026-12-05):** P2 confirmed on decode-only energy (H1 1.83x lower than Falcon3-7B at 8K); end-to-end the gap is 1.19x (Section 2.4). Plot: `results/plots/phase2_batching_charts.png`.
- [x] **E2b decode re-measure (2026-12-05):** length-differencing confirms Falcon3/H1 within 3% (H1 1.81x lower decode J/tok at 8K; 1.16x end-to-end); E2 under-reported Mamba by up to 62% at large B (Section 2.5).
- [x] **E3 content-matched EN/AR (2026-12-05):** on identical ~16K-char Arabic documents H1 uses 3.0x less energy per document than Falcon3-7B (3.5x vs. Mamba); English stays near parity (Section 2.6).
- [x] **E1 capacity probe (2026-12-04):** max concurrency for 3 models x {2K, 8K, 16K}; P1 confirmed (Section 2.3).
- [x] ~~**Multi-request batching in vLLM**~~ (done as E0-E2) (`B >= 16`, `max_num_seqs` sweep): throughput, J/token and peak VRAM vs. batch size; test whether H1's smaller state allows larger batches before KV/state exhaustion.
- [x] ~~**Arabic prompt set + energy per character:**~~ (done as E3, Section 2.6) dedicated Arabic prompts at matched character lengths; report J/char and J/passage alongside J/token.
- [x] **Low-bit kernels with SSM branch protected:** online FP8 in vLLM with the Mamba-2 mixer kept in BF16 (§2.7). Official TII GPTQ/AWQ 4-bit tested in §2.8 (Falcon3 only; H1's GPTQ checkpoints are not servable on vLLM 0.32).
- [x] **Overhead attribution control:** `torch.profiler` kernel-gap trace on the Phase 1 stack (§2.7): GPU idle 55–59% per SSM decode step vs 5% for Falcon3.
- [x] **Re-run `Falcon-H1-7B` TTFT at N=512 and N=4096** (§2.8): first-trial cold-shape spike; warm TTFT 194.6 ± 5.6 ms (512), 1,573.5 ± 7.3 ms (4096).
- [x] **Throughput-vs-TPOT plot, capacity sensitivity, summary quality scoring** (§2.8).
- [x] **Pre-submission review corrections + Mamba B=128/256 re-measure** (§2.9).
- [ ] Self-quantized 4-bit H1 with the Mamba mixer protected (separate phase). Dialectal Arabic (needs human review; skipped).
