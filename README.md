# Where Does the Hybrid Pay Off? Falcon3-7B, Falcon3-Mamba-7B and Falcon-H1-7B on One NVIDIA L4

[![Hardware: NVIDIA L4 24GB GDDR6](https://img.shields.io/badge/GPU-NVIDIA%20L4%2024GB%20GDDR6-76B900?logo=nvidia)](https://www.nvidia.com/en-us/data-center/l4/)
[![Models: TII Falcon 7B Triad](https://img.shields.io/badge/Models-Falcon3%20%7C%20Mamba%20%7C%20Falcon--H1-blue)](https://huggingface.co/tiiuae)
[![Author: Harith Ibrahim](https://img.shields.io/badge/Author-Harith%20Ibrahim-blue.svg)](https://orcid.org/0009-0008-2204-7324)
[![ORCID: 0009-0008-2204-7324](https://img.shields.io/badge/ORCID-0009--0008--2204--7324-green.svg)](https://orcid.org/0009-0008-2204-7324)
[![Google Scholar](https://img.shields.io/badge/Scholar-Harith%20Ibrahim-4285F4.svg?logo=google-scholar&logoColor=white)](https://scholar.google.co.uk/citations?user=D0ZI6BoAAAAJ)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

**Author:** **Harith Ibrahim** ([ORCID: `0009-0008-2204-7324`](https://orcid.org/0009-0008-2204-7324) • [Google Scholar Profile](https://scholar.google.co.uk/citations?user=D0ZI6BoAAAAJ) • [GitHub Profile (@HarithSami)](https://github.com/HarithSami))  
**Dataset Card:** [`results/DATASET_CARD.md`](results/DATASET_CARD.md) • **Single Source of Truth:** [`results/RESULTS.md`](results/RESULTS.md)

**Links:** [Draft paper (PDF)](paper/falcon_7b_hybrid_crossover_paper.pdf) • [Telemetry dataset on Hugging Face](https://huggingface.co/datasets/HarithSami/falcon-7b-hybrid-crossover-telemetry) • [Discussion on the Falcon-H1-7B model page](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/discussions/4)

> This is an independent study. It is not affiliated with or endorsed by the Technology Innovation Institute (TII). The paper is a draft and has not been peer reviewed.

## TL;DR

- **Eager mode is misleading for SSM and hybrid models.** In Hugging Face eager mode, Falcon-H1-7B and Falcon3-Mamba-7B decode about 2x slower than Falcon3-7B. With CUDA graphs in vLLM v1 that gap closes: Mamba is 1.8x to 1.9x faster, and at 8K context it leads Falcon3-7B (17.27 vs 16.55 tok/s).
- **H1 needs less state.** At 16K context, Falcon-H1-7B's persistent state is 771 MiB against 1,792 MiB for Falcon3-7B.
- **24 GB tip.** On vLLM 0.32, a hybrid model needs `max_num_seqs` no higher than its number of Mamba cache blocks, or the engine won't start (58 for H1 at 16K with `gpu_memory_utilization=0.92`). In our first CUDA 12.4 setup the default of 256 ran out of memory for H1, and `--max-num-seqs 8` fixed it.
- **Mixed NF4 trades speed for fidelity.** Keeping Mamba projections in BF16 lowers KL divergence by 17.4% against uniform NF4 on H1, but is slower and uses more energy per token in bitsandbytes eager mode.
- **Phase 2 (batched vLLM serving, [§3b](#3b-phase-2-batched-serving-arabic-content-and-fp8)):** H1's advantage is **capacity**: at 8K it fits 1.86x more concurrent sequences than Falcon3-7B. Filling that capacity (B=10 vs 5) lowers decode energy per token 1.81x, but at the same batch size the two are within 0–7%, and end-to-end with 8K inputs and 128 outputs the gap is 1.16x. On the same Arabic content (FLORES+) H1 uses **3.0x less energy per document**, mostly because its tokenizer needs ~2.7x fewer tokens. FP8 with H1's Mamba mixer kept in BF16 lowers the perplexity drift of uniform FP8 by about a third (+1.31% vs +2.05%), for +1.08 GiB and 11% slower single-stream decode. A profiler trace shows the eager GPU idle 55–59% of each SSM decode step on the profiling host (about 40–45% at Phase 1's step time).
- **Phase 2b follow-ups ([§3b](#3b-phase-2-batched-serving-arabic-content-and-fp8)):** H1's capacity lead holds at other memory budgets (1.87x at 8K). TII's official 4-bit Falcon3 checkpoints match H1-FP8 decode energy at 2.6–4.3x the perplexity cost, and TII's H1 GPTQ checkpoints won't load in current vLLM. An LLM judge scores every model lower on Arabic than on the same English content, but a 384-token output cap (far fewer Arabic characters, and it cut off 97% of H1's Arabic summaries) is part of that gap. H1 has the best Arabic coverage, and Mamba scores below 1.7/5 on faithfulness in both languages.

An empirical hardware-efficiency, post-training quantization, and serving-engine study across the **Technology Innovation Institute's (TII) 7B architectural triad**:
1. **Pure Transformer (GQA):** [`tiiuae/Falcon3-7B-Instruct`](https://huggingface.co/tiiuae/Falcon3-7B-Instruct) (28 layers)
2. **Pure State-Space Model (SSM / Mamba-1):** [`tiiuae/Falcon3-Mamba-7B-Instruct`](https://huggingface.co/tiiuae/Falcon3-Mamba-7B-Instruct) (64 mixer layers)
3. **Parallel Hybrid (Mamba-2 + Attention):** [`tiiuae/Falcon-H1-7B-Instruct`](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct) (44 parallel hybrid layers)

All benchmarks were executed on isolated **NVIDIA L4 (24 GB GDDR6, 300 GB/s peak bandwidth, 72 W TDP)** datacenter GPUs using 50 Hz NVML power sampling (`pynvml`) and the NVML cumulative energy counter. Phase 1 values are $n=5$ independent trials (mean $\pm$ sample std / SE); Phase 2 uses $n=5$ for Falcon3-7B and H1 and $n=3$ for Mamba and the later experiments. Memory figures labelled MiB are computed with 1024².

---

## Executive Summary: Supported Headline Findings

1. **In HF Eager, Falcon3-7B Is Fastest at All Contexts (SSM/Hybrid Gap Is Mostly Launch Overhead):**  
   Under Hugging Face eager execution, `Falcon3-7B` achieves higher decode throughput ($16.43 \rightarrow 11.90\text{ tok/s}$) and lower energy per token ($4.38 \rightarrow 6.05\text{ J/tok}$) than both SSM-based models across all measured sequence lengths from 512 to 16K. While `Falcon3-7B` decode slows by $27.6\%$ due to linear KV cache expansion, Mamba ($9.38 \rightarrow 9.41\text{ tok/s}$) and H1 ($9.02 \rightarrow 9.03\text{ tok/s}$) throughput varies by at most $1.7\%$. The eager deficit of Mamba/H1 is dominated by sequential framework/kernel launch overhead across 44–64 layers rather than inherent architecture inefficiency.
2. **vLLM CUDA Graphs Unlock 1.8–1.9× Decode Speedup for Mamba & H1; Falcon3-Mamba-7B Leads at 8K:**  
   Amortizing kernel launch overhead via CUDA graph capture in `vLLM` v1 yields a **$1.8\text{--}1.9\times$ decode speedup** for `Falcon3-Mamba-7B` ($9.38 \rightarrow 17.26\text{ tok/s}$ at 512; $9.51 \rightarrow 17.27\text{ tok/s}$ at 8K) and `Falcon-H1-7B` ($9.02 \rightarrow 16.59\text{ tok/s}$ at 512; $8.96 \rightarrow 16.15\text{ tok/s}$ at 8K), compared to $1.07\text{--}1.17\times$ for `Falcon3-7B` ($16.43 \rightarrow 17.54\text{ tok/s}$ at 512; $14.19 \rightarrow 16.55\text{ tok/s}$ at 8K), cutting total energy per token by $39\text{--}41\%$ (Mamba) and $39\text{--}42\%$ (H1). Under vLLM at 8K context, **`Falcon3-Mamba-7B` is the fastest and most energy-efficient model** ($17.27 \pm 0.01\text{ tok/s}$, $4.152\text{ J/tok}$), leading `Falcon3-7B` ($16.55 \pm 0.02\text{ tok/s}$, $4.348\text{ J/tok}$) by $4.4\%$ in speed and $4.5\%$ in energy. `Falcon-H1-7B` trails `Falcon3-7B` by $\sim 2.4\%$ at 8K ($16.15 \pm 0.05\text{ tok/s}$, $4.450\text{ J/tok}$).
3. **KV/SSM Persistent State Scaling & Peak VRAM Near-Parity Around 2K:**  
   Analytical persistent state scales linearly for `Falcon3-7B` from $56\text{ MiB}$ at 512 to **$1,792\text{ MiB}$** at 16K. In contrast, `Falcon-H1-7B` reduced KV + Mamba state reaches only **$771\text{ MiB}$** at 16K ($2.3\times$ smaller), while `Falcon3-Mamba-7B` recurrent state remains strictly constant at **$20\text{ MiB}$**. Total peak VRAM reaches **near-parity around 2K context** ($14,900.5\text{ MiB}$ for Falcon3 vs. $14,902.9\text{ MiB}$ for H1, a $2.4\text{ MiB}$ difference), and at 16K H1 peak VRAM is $1,671\text{ MiB}$ lower ($17,038.4\text{ MiB}$ vs. $18,709.2\text{ MiB}$). Pure Mamba peak VRAM grows to $20,412.4\text{ MiB}$ at 16K due to transient prefill workspace in PyTorch eager mode.
4. **Quantization: 200-Unique-Item Benchmark Retains Accuracy; Branch-Aware Trade-Offs on H1:**  
   Across all three models, 4-bit NormalFloat quantization causes no detectable accuracy breakdown on the 200-unique-item evaluation benchmark (accuracy shifts are at most $\sim 1.7\text{ SE}$). On `Falcon-H1-7B`, branch-aware mixed precision (`int4_mixed_ssm`) keeps Mamba projections in native BF16 and quantizes Attention/MLP to NF4, compressing static weights by **$-53.4\%$** ($14,477 \rightarrow 6,740\text{ MiB}$). Compared to uniform NF4 ($4,874\text{ MiB}$) across a 24-passage bilingual corpus ($2,179$ scored tokens), it yields **17.4% lower token-level KL divergence** ($0.091 \pm 0.004$ vs. $0.110 \pm 0.006$; token-level SEs that ignore within-passage correlation, so read this as lower on average) and a lower but not significantly different $\Delta\text{PPL}$ ($+1.96 \pm 1.18\%$ vs. $+2.38 \pm 1.62\%$), but is slower and less energy-efficient under eager bitsandbytes at 8K ($6.64\text{ tok/s}$, $8.162\text{ J/tok}$ vs. $6.66\text{ tok/s}$, $7.301\text{ J/tok}$). In bitsandbytes, NF4 slows SSM decode while accelerating `Falcon3-7B` ($14.19 \rightarrow 18.58\text{ tok/s}$). Mixed precision on pure Mamba quantizes almost nothing ($13,880.7$ vs. $13,896.7\text{ MiB}$) and serves as a positive control confirming skip-list functionality ($\text{KL} = 0.0045$).

---

## 1. 7B Architecture Crossover (HF Eager BF16, Context 512 to 16,384)

![7B Architecture Crossover Charts](results/plots/benchmark_crossover_charts.png)

*Figure 1: 2x2 publication grid showing (a) decode throughput vs. context length in HF eager, (b) persistent state vs. peak prefill $\Delta$VRAM, (c) total decode energy per token, and (d) prefill TTFT on NVIDIA L4 (24 GB GDDR6).*

All measurements represent $n=5$ independent trials (mean $\pm$ sample std). Static model weights: `Falcon3-7B` 14,220.3 MiB, `Falcon3-Mamba-7B` 13,896.7 MiB, `Falcon-H1-7B` 14,477.3 MiB.

| Architecture (`model_id`) | Context | TTFT (ms) | Decode (`tok/s`) | Persist. State MiB (analytical) | Peak VRAM (MiB) | Total Energy (`J/tok`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 512 | 153.5±7.0 | 16.43±0.03 | 56 | 14492.4 | 4.376±0.034 |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 2048 | 552.0±6.2 | 15.91±0.02 | 224 | 14900.5 | 4.529±0.011 |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 4096 | 1247.5±7.8 | 15.30±0.01 | 448 | 15444.6 | 4.714±0.015 |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 8192 | 2674.1±23.1 | 14.19±0.03 | 896 | 16532.8 | 5.074±0.012 |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 16384 | 5695.5±20.5 | 11.90±0.04 | 1792 | 18709.2 | 6.052±0.027 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 512 | 225.0±5.2 | 9.38±0.03 | 20 | 14258.4 | 7.005±0.110 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 2048 | 819.9±8.6 | 9.45±0.04 | 20 | 14853.9 | 6.788±0.084 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 4096 | 1779.7±3.6 | 9.48±0.02 | 20 | 15648.0 | 7.075±0.045 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 8192 | 3605.4±56.5 | 9.51±0.06 | 20 | 17236.1 | 7.035±0.063 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 16384 | 7089.0±179.8 | 9.41±0.08 | 20 | 20412.4 | 7.045±0.185 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 512 | 258.2±175.4† | 9.02±0.05 | 89 | 14674.1 | 7.044±0.213 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 2048 | 680.4±12.5 | 9.06±0.08 | 155 | 14902.9 | 7.489±0.115 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 4096 | 1593.0±101.3† | 9.11±0.05 | 243 | 15208.0 | 7.604±0.053 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 8192 | 3259.3±46.1 | 8.96±0.03 | 419 | 15818.1 | 7.676±0.124 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 16384 | 6892.5±73.0 | 9.03±0.07 | 771 | 17038.4 | 7.855±0.138 |

† The large std comes from a first-trial cold-shape spike. A re-run with per-trial logging gives warm TTFT of 194.6±5.6 ms (512) and 1,573.5±7.3 ms (4096), excluding trial 1 ([§3b](#3b-phase-2-batched-serving-arabic-content-and-fp8)).

### Key Observations
- `Falcon3-7B` eager decode degrades by $27.6\%$ ($16.43 \rightarrow 11.90\text{ tok/s}$) and total energy per token increases by $38.3\%$ ($4.38 \rightarrow 6.05\text{ J/tok}$) as context expands from 512 to 16K. In contrast, `Falcon3-Mamba-7B` and `Falcon-H1-7B` decode throughput is flat within $\sim 1.7\%$ (1.4–1.7%) across the entire range.
- In HF eager execution, `Falcon3-7B` is faster and more energy-efficient than both SSM models at every context up to 16K. This gap reflects Python and framework launch latency across 44–64 layers (see Section 3).
- Persistent state at 16K reaches 1,792 MiB for `Falcon3-7B`, 771 MiB for `Falcon-H1-7B` ($2.3\times$ reduction), and 20 MiB for `Falcon3-Mamba-7B`.
- Total peak VRAM exhibits near-parity around 2K context ($14,900.5\text{ MiB}$ vs. $14,902.9\text{ MiB}$, a 2.4 MiB difference). At 16K context, `Falcon-H1-7B` peak VRAM is 1,671 MiB lower than `Falcon3-7B`. Pure Mamba peak VRAM reaches 20,412.4 MiB at 16K due to transient prefill workspace allocations in the HF execution path.

---

## 2. Branch-Aware Quantization Ablation (`bf16` vs. `int4_uniform` vs. `int4_mixed_ssm`)

![7B Quantization Ablation Charts](results/plots/benchmark_quant-ablation_charts.png)

*Figure 2: 2x2 publication grid showing (a) relative $\Delta$PPL% vs. static weight footprint, (b) token-level logit $\text{KL}(P_{\text{bf16}} \parallel Q)$, (c) 200-unique-item zero-shot benchmark accuracy, and (d) total decode energy per token at 8K context.*

Latency and energy metrics represent $n=5$ trials at 8K context (TTFT at 2K). Quality metrics are context-independent and scored across a 24-passage bilingual corpus (`Falcon3-7B`: 3,751 tokens; `Falcon3-Mamba-7B`: 4,511 tokens; `Falcon-H1-7B`: 2,179 tokens) and a 200-unique-item zero-shot benchmark. Standard errors: SE for $\Delta$PPL is passage-level ($n=24$ passages); SE for KL is token-level; SE for accuracy is binomial ($N=200$ unique items).

| Architecture (`model_id`) | Precision | Weights (MiB) | $\Delta$PPL % ±SE | KL ±SE | Top-1 % | Acc % ±SE ($N=200$) | Decode @ 8K (`tok/s`) | Energy @ 8K (`J/tok`) | Peak VRAM @ 8K (MiB) | TTFT @ 2K (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pure Transformer (7B)** (`Falcon3-7B`) | `bf16` | 14220.3 | 0 | 0 | 100 | 75.0±3.1 | 14.19±0.03 | 5.074±0.012 | 16532.8 | 552.0 |
| **Pure Transformer (7B)** (`Falcon3-7B`) | `int4_uniform` | 4808.4 | −2.86±1.94 | 0.169±0.009 | 82.2 | 71.0±3.2 | 18.58±0.09 | 3.851±0.021 | 7120.8 | 634.1 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | `bf16` | 13896.7 | 0 | 0 | 100 | 50.0±3.5 | 9.51±0.06 | 7.035±0.063 | 17236.1 | 819.9 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | `int4_uniform` | 4359.0 | +2.95±0.85 | 0.063±0.002 | 88.3 | 55.5±3.5 | 7.29±0.02 | 6.635±0.021 | 7698.5 | 916.0 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | `int4_mixed_ssm` | 13880.7 | −0.28±0.21 | 0.0045±0.0001 | 97.5 | 49.0±3.5 | 7.12±0.03 | 8.271±0.035 | 17220.1 | 838.5 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | `bf16` | 14477.3 | 0 | 0 | 100 | 90.0±2.1 | 8.96±0.03 | 7.676±0.124 | 15818.1 | 680.4 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | `int4_uniform` | 4874.2 | +2.38±1.62 | 0.110±0.006 | 84.5 | 93.5±1.7 | 6.66±0.02 | 7.301±0.080 | 6215.0 | 736.4 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | `int4_mixed_ssm` | 6739.7 | +1.96±1.18 | 0.091±0.004 | 85.6 | 93.0±1.8 | 6.64±0.05 | 8.162±0.086 | 8080.5 | 735.1 |

### Key Observations
- **No Catastrophic Breakdown:** Accuracy differences across precision configurations on the 200-unique-item benchmark are at most $\sim 1.7\text{ SE}$ for every model (`Falcon3-Mamba-7B`: $50.0\% \rightarrow 55.5\% \rightarrow 49.0\%$; `Falcon-H1-7B`: $90.0\% \rightarrow 93.5\% \rightarrow 93.0\%$).
- **Control on Pure Mamba:** `int4_mixed_ssm` on pure Mamba quantizes almost no parameters ($13,880.7$ vs. $13,896.7\text{ MiB}$), as Mamba has no non-recurrent attention/MLP layers. It acts as a control confirming that skipping `mamba` protects the SSM path ($\text{KL} = 0.0045$).
- **Trade-Offs on Parallel Hybrid (H1):** On `Falcon-H1-7B`, `int4_mixed_ssm` keeps Mamba projections in native BF16 and quantizes Attention/MLP projections to NF4, compressing weights from 14,477 MiB to 6,740 MiB ($-53.4\%$). Compared to uniform NF4, it achieves **17.4% lower KL divergence** ($0.091 \pm 0.004$ vs. $0.110 \pm 0.006$; 2,179 scored tokens; the token-level SEs ignore within-passage correlation, so read this as lower on average) and a lower but not significantly different $\Delta$PPL ($+1.96 \pm 1.18\%$ vs. $+2.38 \pm 1.62\%$). However, it requires 1,866 MiB more memory than uniform NF4 and is slower-or-equal and less energy-efficient at 8K context ($8.162$ vs. $7.301\text{ J/tok}$). TTFT at 2K is essentially unchanged ($735.1$ vs. $736.4\text{ ms}$).
- **VRAM Footprint:** Peak VRAM for `Falcon-H1-7B` `int4_mixed_ssm` reaches 7,001 MiB at 512 context and 8,080.5 MiB at 8K context, against 6,215.0 MiB for uniform NF4 at 8K.
- **bitsandbytes Kernel Overhead:** In eager bitsandbytes, NF4 dequantization slows SSM decode throughput (`Falcon-H1-7B`: $8.96 \rightarrow 6.64\text{--}6.66\text{ tok/s}$; `Falcon3-Mamba-7B`: $9.51 \rightarrow 7.12\text{--}7.29\text{ tok/s}$) while accelerating `Falcon3-7B` ($14.19 \rightarrow 18.58\text{ tok/s}$, a $+30.9\%$ throughput boost and $-24\%$ reduction in total J/tok).
- **Corpus Sensitivity:** `Falcon3-7B` `int4_uniform` $\Delta$PPL is slightly negative ($-2.86 \pm 1.94\%$) due to passage-level variance across the 24-passage corpus; token-level KL divergence ($0.169 \pm 0.009$) provides the more direct measure of logit distribution shift.

---

## 3. vLLM (CUDA Graphs) vs. HF Eager: Roofline MFU/MBU & Energy

![7B vLLM vs HF Roofline MFU/MBU Charts](results/plots/benchmark_vllm_mfu_charts.png)

*Figure 3: 2x2 publication grid showing (a) decode throughput comparison between vLLM CUDA graphs and HF eager, (b) analytical GDDR6 Model Bandwidth Utilization (MBU %), (c) total decode energy per token, and (d) prefill TTFT on NVIDIA L4 (24 GB GDDR6).*

All measurements represent $n=5$ independent trials (mean $\pm$ sample std). Batch size 1, greedy decoding, 128 decode tokens. MFU is $0.11\text{--}0.24\%$ across all configurations, as batch-1 decode is strictly memory-bandwidth bound.

| Architecture (`model_id`) | Context | Engine | TTFT (ms) | Decode (`tok/s`) | Total Energy (`J/tok`) | MBU % (analytical) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 512 | `hf_eager` | 153.5±7.0 | 16.43±0.03 | 4.376±0.034 | 82.0 |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 512 | `vllm` | 146.8±4.8 | 17.54±0.02 | 4.079±0.063 | 87.6 |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 2048 | `hf_eager` | 552.0±6.2 | 15.91±0.02 | 4.529±0.011 | 80.4 |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 2048 | `vllm` | 554.4±6.1 | 17.34±0.02 | 4.145±0.017 | 87.6 |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 8192 | `hf_eager` | 2674.1±23.1 | 14.19±0.03 | 5.074±0.012 | 75.0 |
| **Pure Transformer (7B)** (`Falcon3-7B`) | 8192 | `vllm` | 2367.3±26.9 | 16.55±0.02 | 4.348±0.011 | 87.5 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 512 | `hf_eager` | 225.0±5.2 | 9.38±0.03 | 7.005±0.110 | 45.7 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 512 | `vllm` | 221.9±6.5 | 17.26±0.04 | 4.140±0.062 | 84.1 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 2048 | `hf_eager` | 819.9±8.6 | 9.45±0.04 | 6.788±0.084 | 46.0 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 2048 | `vllm` | 859.9±11.7 | 17.29±0.01 | 4.152±0.012 | 84.3 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 8192 | `hf_eager` | 3605.4±56.5 | 9.51±0.06 | 7.035±0.063 | 46.3 |
| **Pure SSM / Mamba (7B)** (`Falcon3-Mamba-7B`) | 8192 | `vllm` | 3354.2±15.0 | 17.27±0.01 | 4.152±0.012 | 84.2 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 512 | `hf_eager` | 258.2±175.4 | 9.02±0.05 | 7.044±0.213 | 46.0 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 512 | `vllm` | 176.2±9.7 | 16.59±0.02 | 4.294±0.089 | 84.8 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 2048 | `hf_eager` | 680.4±12.5 | 9.06±0.08 | 7.489±0.115 | 46.4 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 2048 | `vllm` | 623.0±6.8 | 16.42±0.03 | 4.390±0.010 | 84.4 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 8192 | `hf_eager` | 3259.3±46.1 | 8.96±0.03 | 7.676±0.124 | 46.7 |
| **Parallel Hybrid (7B)** (`Falcon-H1-7B`) | 8192 | `vllm` | 2643.0±8.9 | 16.15±0.05 | 4.450±0.019 | 84.5 |

### Key Observations
- **CUDA Graph Amortization:** vLLM CUDA graphs speed up decode throughput by **$1.8\text{--}1.9\times$** for Mamba ($9.38 \rightarrow 17.26\text{ tok/s}$ at 512; $9.51 \rightarrow 17.27\text{ tok/s}$ at 8K) and H1 ($9.02 \rightarrow 16.59\text{ tok/s}$ at 512; $8.96 \rightarrow 16.15\text{ tok/s}$ at 8K), compared to $1.07\text{--}1.17\times$ for Falcon3-7B, cutting total energy per token by $39\text{--}41\%$ (Mamba) and $39\text{--}42\%$ (H1).
- **vLLM 8K Crossover:** Under vLLM at 8K context, **`Falcon3-Mamba-7B` is the fastest and most efficient model** ($17.27 \pm 0.01\text{ tok/s}$, $4.152\text{ J/tok}$), leading `Falcon3-7B` ($16.55 \pm 0.02\text{ tok/s}$, $4.348\text{ J/tok}$) by $4.4\%$ in speed and $4.5\%$ in energy. **`Falcon-H1-7B` does not overtake `Falcon3-7B`** at 8K ($16.15 \pm 0.05$ vs. $16.55 \pm 0.02\text{ tok/s}$), trailing by $\sim 2.4\%$.
- **Analytical Model Bandwidth Utilization (MBU %):** Under vLLM, analytical MBU reaches $\sim 87.5\%$ for `Falcon3-7B`, $\sim 84.2\%$ for `Falcon3-Mamba-7B`, and $\sim 84.5\%$ for `Falcon-H1-7B`, compared to $\sim 46\%$ for eager SSM execution.
- **Serving Configuration Requirements:** On vLLM 0.32, hybrid models need `max_num_seqs` no higher than the number of Mamba cache blocks, or the engine refuses to start (58 for H1 at 16K, `gpu_memory_utilization=0.92`); pure Falcon3-Mamba-7B ran with 256 at 2K and 8K. In our first CUDA 12.4 setup the default of 256 pre-allocated about 16.8 GiB of Mamba state for H1 and ran out of memory (`max_num_seqs=8` fixed it), and FlashInfer JIT compilation passed `--compress-mode=size` (a CUDA 12.8+ flag), which `VLLM_USE_FLASHINFER_SAMPLER=0` avoided.

---

## 3b. Phase 2: Batched Serving, Arabic Content, and FP8

Same L4, `vllm==0.32.0`, all requests submitted at once, 128 generated tokens. Prompts are synthetic token IDs (except E3), and `max_num_batched_tokens = max_model_len`, so vLLM prefills about one prompt per step. Decode figures use 128-vs-64-token length differencing (prefill cancels), which is only valid while B ≤ 64; Mamba at B=128/256 was re-measured with 448-vs-320 tokens. End-to-end figures include prefill. Standard deviations are within one container; across containers, large-batch throughput moved by up to ~9%. Full tables and caveats: [`results/RESULTS.md` §3b](results/RESULTS.md), [`research_findings_log.md` §2.3–2.9](research_findings_log.md), plan: [`PHASE2_PLAN.md`](PHASE2_PLAN.md).

![Phase 2 batched serving](results/plots/phase2_batching_charts.png)

| 8K context, best batch within capacity | Falcon3-7B | Falcon-H1-7B | Falcon3-Mamba-7B |
|---|---:|---:|---:|
| Max concurrent sequences (vLLM) | 5.45 | 10.1 | 302 (267 in the large-batch engines) |
| Decode J/token | 1.137 (B=5) | 0.628 (B=10) | **0.048** (B=256) |
| End-to-end J/token (8K in, 128 out) | 2.46 | 2.13 | **2.04** (B=256) |

- **At the same batch size the two attention models are within 0–7%** (8K, B=4: 1.286 vs 1.252 J/tok; 16K, B=2: 2.590 vs 2.432; 2K, B=16: Falcon3 4% lower). The best-batch gap is a capacity effect.
- 16K: capacity 2.09 vs 4.92 (2.35x); best-batch decode 2.590 vs 1.424 J/tok. At 2K the two attention models tie (Falcon3 fits 23, not 22: vLLM sizes capacity at N+192 tokens).
- Mamba decodes cheapest at large batch but its prefill is 1.4–1.5x slower, so end-to-end it is only ~4% below H1, and it scores 50% vs 90% on the 200-item suite.

![Phase 2 Arabic vs English](results/plots/phase2_e3_arabic_english.png)

| Same FLORES+ content, J per document | Falcon3-7B | Falcon-H1-7B | Falcon3-Mamba-7B |
|---|---:|---:|---:|
| English, ~16K chars | 179 | **149** | 173 |
| Arabic, ~16K chars | 502 | **166** | 586 |

![Phase 2 FP8 and profiler](results/plots/phase2_e4_fp8_profiler.png)

- **FP8 (online W8A8):** halves weights for Falcon3-7B and H1 and more than doubles 8K capacity (12.0 / 23.0). End-to-end at 8K they tie (1.51 vs 1.52–1.57 J/tok); at capacity H1 keeps 1.3–1.6x lower decode energy (B=23/20 vs 12). Keeping H1's Mamba mixer in BF16 (`ignore=["*.mixer.*"]`) cuts PPL drift from +2.05% to +1.31% (about a third; paired per-passage difference 1.00 ± 0.54 points, suggestive) for +1.08 GiB, and is 11% slower at B=1 (23.1 vs 26.1 tok/s); at capacity the two are within container noise. vLLM's online FP8 quantizes 0 layers of Falcon3-Mamba-7B.
- **Profiler control:** in HF eager the GPU does 59–64 ms of kernel work per token for all three models, but the SSM models take 142 ms per token: the GPU idles 55–59% while the host issues ~3,000 tiny kernels. That host was slower than Phase 1's; at Phase 1's step time (~106 ms) the idle share would be about 40–45%.

**Phase 2b follow-ups** ([`results/phase2/phase2b_summary.json`](results/phase2/phase2b_summary.json), [log §2.8](research_findings_log.md)):

![Throughput vs per-user TPOT](results/plots/phase2_throughput_vs_tpot.png)

- **Latency:** within capacity, Falcon3 and H1 keep the steady-state decode step (after all prompts are prefilled) at 58–90 ms, so on one L4 memory capacity binds before a 100 ms target does. Stalls while other requests prefill (about one prompt's prefill per later request, 0.5–5.6 s per prompt at 2K–16K) are not in the plot.
- **Capacity sensitivity:** at `gpu_memory_utilization` 0.90 / 0.92 / 0.94, H1/Falcon3 is 1.87 / 1.86 / 1.87x at 8K and 2.35 / 2.35 / 2.32x at 16K.
- **Official TII 4-bit checkpoints at 8K:** Falcon3-7B GPTQ-Int4 and AWQ both fit 15.7 sequences and reach 0.35–0.37 decode J/tok (H1 FP8: 0.31–0.37), but cost +5.3–5.6% perplexity (H1 FP8: +1.3–2.1%) and are worse end-to-end than Falcon3 FP8 (1.94 vs 1.51 J/tok). **TII's Falcon-H1-7B GPTQ checkpoints (Int4 and Int8) can't be served on vLLM 0.32.** They use `desc_act=True`, which vLLM no longer supports.
- **Summary quality on the E3 documents** (LLM judge Qwen2.5-72B-Instruct-AWQ, 1–5, 32 docs per cell; summaries kept private):

| Model | English faithfulness / coverage | Arabic faithfulness / coverage | Arabic summaries that drift into English |
|---|---:|---:|---:|
| Falcon3-7B | 4.00 / 3.12 | 3.03 / 1.34 | 0 / 32 |
| Falcon-H1-7B | **4.38 / 3.50** | **3.56 / 2.75** | 11 / 32 |
| Falcon3-Mamba-7B | 1.62 / 1.53 | 1.19 / 1.09 | 0 / 32 |

  Caveat: the 384-token cap allows ~490 Arabic characters for Falcon3 and ~380 for Mamba against ~1,800 in English, and cut off 97% of H1's Arabic summaries (53% in English), so part of the Arabic gap is the cap. H1 leads clearly on Arabic coverage only; its faithfulness lead is within ~1.6 SE, and Falcon3 scores higher on Arabic fluency. The cheapest model per token (Mamba) scores below 1.7/5 on faithfulness, so energy per token isn't the whole story. These are single-judge scores with no human check.

---

## 4. Open-Source vLLM Energy & Roofline MFU/MBU Profiler

[`src/vllm_energy_mfu_profiler.py`](src/vllm_energy_mfu_profiler.py) is a standalone NVML telemetry and Roofline efficiency profiler for **Transformer, Mamba/SSM, and Parallel Hybrid (`Falcon-H1`)** models in `vLLM` or PyTorch.

### Quickstart Usage

```python
from transformers import AutoConfig
from vllm import LLM, SamplingParams
from src.vllm_energy_mfu_profiler import VLLMEnergyMFUProfiler, build_architecture_profile

model_id = "tiiuae/Falcon-H1-7B-Instruct"
hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
weights_bytes = int(14477.3 * (1024**2))

profiler = VLLMEnergyMFUProfiler(device_index=0, poll_interval_s=0.02)
profiler.calibrate_idle_floor(duration_s=2.0)

arch_profile = build_architecture_profile(model_id, hf_config, weights_bytes, precision="bf16")

llm = LLM(
    model=model_id,
    trust_remote_code=True,
    dtype="bfloat16",
    max_num_seqs=8,              # hybrids: keep <= Mamba cache blocks (vLLM 0.32 refuses to start otherwise)
    gpu_memory_utilization=0.92,
)

with profiler.profile_generation(
    arch=arch_profile,
    weights_vram_bytes=weights_bytes,
    engine="vllm_cudagraph",
    precision="bf16",
    context_length=8192,
    decode_tokens=128,
) as session:
    _ = llm.generate(["Your prompt here..."], SamplingParams(temperature=0.0, max_tokens=128))

print(session.report.to_dict())
```

---

## 5. Scope & Limitations

1. **200-Unique-Item Evaluation Benchmark:** The 200-item zero-shot multiple-choice benchmark spans 4 domains $\times$ 50 genuinely unique questions (50 linear equations, 50 systems/ML architecture questions, 50 Arabic/UAE/science questions, and 50 multi-needle key-value recall tasks). While every question is distinct, a 200-item probe has a binomial standard error of $\sim 1.7\text{--}3.5\%$ and is intended to detect functional degradation rather than replace multi-thousand-item suites (e.g., full MMLU). Continuous token-level KL divergence and corpus perplexity across the 24-passage bilingual corpus ($2,179\text{--}4,511$ tokens) serve as the primary sensitivity metrics.
2. **Analytical MBU Model:** Model Bandwidth Utilization is calculated analytically from model weights and sequence-dependent persistent state divided by peak hardware GDDR6 bandwidth (300 GB/s). It does not read hardware performance counters and omits activation, logit, and intermediate memory traffic.
3. **Container Idle Floor Variation:** Datacenter container pre-load idle power varied across serverless instances from 13.5 W to 35.4 W (and post-load idle reached 36.1 W to 44.4 W). Total J/tok is the primary metric; dynamic J/tok is reported as secondary.
4. **Batch Size Scope:** Phase 1 runs at batch size 1. Phase 2 (§3b) covers batching with one workload shape (synthetic token-ID prompts, all requests at once, equal lengths, 128 outputs, one prefill per scheduler step). The TPOT plot shows steady-state decode only; there are no realistic arrival patterns, so TTFT and stalls under load aren't measured. Phase 2 standard deviations are within one container.
5. **Summary quality:** one LLM judge (Qwen2.5-72B-Instruct-AWQ), no human validation, Modern Standard Arabic news text (FLORES+) built from concatenated unrelated sentences, and summaries capped at 384 tokens, which leaves far fewer characters for Arabic than for English and was not disclosed to the judge. Dialectal Arabic is not tested.
6. **Different Software Stacks Across Engines:** The HF eager runs and the vLLM runs used different containers (CUDA 12.4, `torch==2.5.1`, `transformers==4.57.6` vs. `torch==2.13.0+cu130`, `transformers==5.19.0`; see Section 6). The engine comparison therefore also varies the software stack.
7. **Launch-Overhead Attribution:** rests on a `torch.profiler` trace on the Phase 1 stack (§3b, GPU idle 55–59% per SSM decode step), in a container whose host was slower for eager SSM decode than Phase 1's; the exact idle share is host-dependent.

---

## 6. Reproducibility & Modal Execution

### Software & Hardware Environment
- **Hardware:** Isolated NVIDIA L4 GPU, 24 GB GDDR6, 300 GB/s bandwidth, 72 W TDP.
- **NVIDIA Driver:** `610.57.04`
- **HF Eager & Quantization Container:** CUDA `12.4`, `torch==2.5.1+cu124`, `transformers==4.57.6`, `mamba_ssm==2.3.1`, `causal_conv1d==1.7.0`, `flash_attn==2.8.3.post2`, `bitsandbytes==0.50.2`.
- **vLLM v1 Container:** `vllm==0.32.0` (`torch==2.13.0+cu130`, `transformers==5.19.0`).

### Model Revision Hashes
- `tiiuae/Falcon3-7B-Instruct`: `1e57a0ecd176c7c139f289c60a74e57f887c3dfb`
- `tiiuae/Falcon3-Mamba-7B-Instruct`: `79268d5c8e650ec0ec24aad2729bfc906f569580`
- `tiiuae/Falcon-H1-7B-Instruct`: `41e72f27effbab80cd45b6e884688452253a3686`

### Reproducing on Modal Serverless GPUs

```bash
# Set up environment and credentials
pip install -r requirements.txt
modal secret create huggingface-secret HF_TOKEN=$HF_TOKEN

# 1. 1B / 1.5B Smoke Test (validating fused kernels and precision baselines)
python src/run_modal_cli.py run src/modal_benchmark.py --mode smoke

# 2. 7B 3-Architecture BF16 Crossover (512 to 16,384 context length)
python src/run_modal_cli.py run src/modal_benchmark.py --mode crossover

# 3. 7B Branch-Aware Quantization Ablation (bf16 vs. int4_uniform vs. int4_mixed_ssm)
python src/run_modal_cli.py run src/modal_benchmark.py --mode quant-ablation

# 4. 7B vLLM CUDA-Graph vs. HF Eager Roofline MFU/MBU Benchmark
python src/run_modal_cli.py run src/modal_vllm_benchmark.py

# 5. Recompute Analytical Roofline Data
python src/recompute_hf_roofline.py

# 6. Regenerate 2x2 Publication Plots
python src/plot_results.py results/benchmark_crossover.json
python src/plot_results.py results/benchmark_quant-ablation.json
python src/plot_results.py results/benchmark_vllm_mfu.json

# 7. Phase 2 / 2b: batched vLLM 0.32 serving (stages run in order; results in results/phase2/)
#    E3 and the summary stages rebuild FLORES+ documents at run time (needs HF access to openlanguagedata/flores_plus)
for s in smoke capacity sweep mamba_ext diff followup mamba_long content fp8 capsens int4 int4h1 summaries judge; do
  modal run src/modal_vllm_batching.py --stage $s
done
modal run src/modal_eager_profiler.py          # E4 eager profiler traces
modal run src/modal_ttft_rerun.py::ttft_rerun  # H1 TTFT re-run with per-trial values
python src/analyze_eager_traces.py
python src/analyze_phase2b.py
python src/plot_phase2.py
```

---

## 7. Repository Structure

```text
├── CITATION.cff                             # Citation metadata
├── LICENSE                                  # Apache 2.0 License
├── README.md                                # Public repository documentation
├── pyproject.toml                           # Package configuration and dependencies
├── requirements.txt                         # Python runtime dependencies
├── research_findings_log.md                 # Living engineering notebook and v2 change summary
├── paper/
│   ├── falcon_7b_hybrid_crossover_paper.pdf # Compiled technical paper
│   ├── falcon_7b_hybrid_crossover_paper.tex # LaTeX source code
│   ├── arxiv_abstract.txt                   # Plain-text abstract for the arXiv form
│   └── *.pdf                                # Figure copies used when building from paper/ alone
├── results/
│   ├── DATASET_CARD.md                      # Hugging Face dataset documentation
│   ├── RESULTS.md                           # Single source of truth (v2 5-trial consolidated numbers)
│   ├── benchmark_smoke.json                 # 1B/1.5B initial validation benchmark
│   ├── benchmark_crossover.json             # 7B BF16 crossover sweep (512 to 16K, n=5)
│   ├── benchmark_quant-ablation.json        # 7B quantization ablation benchmark (n=5)
│   ├── benchmark_vllm_mfu.json              # 7B vLLM vs HF eager roofline benchmark (n=5)
│   ├── raw_50hz_crossover_traces.json       # 50 Hz power telemetry traces for crossover runs
│   ├── raw_50hz_quant-ablation_traces.json  # 50 Hz power telemetry traces for quant ablation
│   ├── raw_50hz_vllm_traces.json            # 50 Hz power telemetry traces for vLLM runs
│   ├── phase2/                              # Phase 2 results: capacity (e1*), batching (e2*, e2c Mamba re-measure),
│   │                                        #   Arabic/English (e3*), FP8/profiler/4-bit (e4*), TTFT re-run, traces/
│   └── plots/
│       ├── benchmark_crossover_charts.png   # 2x2 crossover figure (PNG)
│       ├── benchmark_crossover_charts.pdf   # 2x2 crossover figure (Vector PDF)
│       ├── benchmark_quant-ablation_charts.png # 2x2 quant ablation figure (PNG)
│       ├── benchmark_quant-ablation_charts.pdf # 2x2 quant ablation figure (Vector PDF)
│       ├── benchmark_vllm_mfu_charts.png    # 2x2 vLLM roofline figure (PNG)
│       ├── benchmark_vllm_mfu_charts.pdf    # 2x2 vLLM roofline figure (Vector PDF)
│       ├── benchmark_smoke_charts.png       # 1B/1.5B smoke figure
│       └── phase2_*.png / .pdf              # Phase 2 figures (batching, Arabic/English, FP8/profiler, TPOT)
└── src/
    ├── analyze_eager_traces.py              # Phase 2: GPU busy/idle from the eager profiler traces
    ├── analyze_phase2b.py                   # Phase 2b numeric summary
    ├── build_parallel_prompt_set.py         # Phase 2: content-matched FLORES+ prompts (text stays local)
    ├── modal_benchmark.py                   # Modal L4 benchmark for crossover and quant-ablation
    ├── modal_eager_profiler.py              # Phase 2: torch.profiler trace of HF eager decode
    ├── modal_ttft_rerun.py                  # Phase 2b: H1 TTFT re-run
    ├── modal_vllm_batching.py               # Phase 2: batched vLLM serving (capacity, batching, E3, E4, E2c)
    ├── modal_vllm_benchmark.py              # Modal L4 benchmark for vLLM CUDA graphs
    ├── plot_phase2.py                       # Phase 2 figures
    ├── plot_results.py                      # 2x2 publication plot generator
    ├── recompute_hf_roofline.py             # Script to compute analytical GDDR6 MBU/MFU
    ├── recompute_mfu.py                     # MFU recomputation (attention FLOPs per query head)
    ├── run_modal_cli.py                     # DNS-resilient wrapper for Modal CLI
    ├── tokenizer_fertility.py               # Arabic/English tokens-per-character comparison
    └── vllm_energy_mfu_profiler.py          # Standalone NVML energy & roofline profiler
```

---

## Citation

If you use this work, please cite the draft below (or see [`CITATION.cff`](CITATION.cff)).

```bibtex
@techreport{ibrahim2026falcon7bcrossover,
  title       = {Where Does the Hybrid Pay Off? Single-Stream, Batched, and Arabic Inference Efficiency of Falcon3-7B, Falcon3-Mamba-7B, and Falcon-H1-7B on One NVIDIA L4},
  author      = {Ibrahim, Harith},
  year        = {2026},
  institution = {Independent Research},
  note        = {Empirical evaluation of Falcon3-7B, Falcon3-Mamba-7B, and Falcon-H1-7B on one NVIDIA L4 GPU}
}
```
