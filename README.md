# Where Does the Hybrid Pay Off? Falcon3-7B, Falcon3-Mamba-7B and Falcon-H1-7B on One NVIDIA L4

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![GPU: NVIDIA L4 24GB](https://img.shields.io/badge/GPU-NVIDIA%20L4%2024GB-76B900?logo=nvidia)](https://www.nvidia.com/en-us/data-center/l4/)
[![Dataset: Hugging Face](https://img.shields.io/badge/Dataset-Hugging%20Face-yellow)](https://huggingface.co/datasets/HarithSami/falcon-7b-hybrid-crossover-telemetry)

Code, raw telemetry and an energy/roofline profiler for a benchmark of TII's 7B triad on a single 24 GB L4: [`Falcon3-7B-Instruct`](https://huggingface.co/tiiuae/Falcon3-7B-Instruct) (Transformer), [`Falcon3-Mamba-7B-Instruct`](https://huggingface.co/tiiuae/Falcon3-Mamba-7B-Instruct) (Mamba-1) and [`Falcon-H1-7B-Instruct`](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct) (parallel Mamba-2 + attention hybrid). It covers single-stream decode, batched vLLM serving, Arabic vs English cost on identical content, and quantization (NF4, FP8, TII's 4-bit checkpoints).

**Links:** [Paper (PDF)](paper/falcon_7b_hybrid_crossover_paper.pdf) | [Telemetry dataset (Hugging Face)](https://huggingface.co/datasets/HarithSami/falcon-7b-hybrid-crossover-telemetry) | [All numbers: `results/RESULTS.md`](results/RESULTS.md) | [Dataset card](results/DATASET_CARD.md) | [Discussion on the H1 model page](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/discussions/4) | [Cite](#citation)

**Author:** Harith Ibrahim ([ORCID](https://orcid.org/0009-0008-2204-7324), [Google Scholar](https://scholar.google.co.uk/citations?user=D0ZI6BoAAAAJ), [GitHub](https://github.com/HarithSami)).

> Independent study, not affiliated with or endorsed by the Technology Innovation Institute (TII). The paper is a draft and has not been peer reviewed. The paper is the source of truth; if this README and the paper disagree, trust the paper.

## Key findings

On one L4 the hybrid pays off in memory capacity and on Arabic, not in cheaper decode steps.

- **Single stream: eager mode misleads.** In Hugging Face eager mode both SSM models decode about 2x slower than Falcon3-7B (9.0-9.5 vs 14-16 tok/s). A `torch.profiler` trace shows the GPU idle 55-59% of each SSM step on the profiling host (about 40-45% at Phase 1's step time), pointing to host kernel-launch overhead. With CUDA graphs in vLLM both SSM models speed up 1.8-1.9x, cut energy per token by 39-42%, and at 8K the three models are within about 7% (Mamba 17.27, Falcon3-7B 16.55, H1 16.15 tok/s).
- **State size.** At 16K tokens persistent state is 1,792 MiB for Falcon3-7B, 771 MiB for H1 (2.3x less) and a constant 20 MiB for Mamba.
- **Batched serving: capacity, not cheaper steps.** H1 fits 1.86x more concurrent 8K sequences than Falcon3-7B (10.1 vs 5.45) and 2.35x more at 16K. Filling that capacity lowers decode energy per token 1.81x at 8K (B=10 vs 5), but at equal batch size the two are within 0-7%, and end-to-end (8K in, 128 out) the gap is 1.16x. Falcon3-Mamba-7B has the lowest decode energy (about 0.05 J/token at B=256) but is only ~4% below H1 end-to-end because its prefill is 1.4-1.5x slower.
- **Arabic.** On identical FLORES+ content, H1 uses 3.0x less energy per ~16K-character Arabic document than Falcon3-7B (166 vs 502 J), mostly because its tokenizer needs 2.7x fewer tokens; in English the three are within 1.2x. An LLM judge scores every model lower on Arabic, partly because the 384-token output cap truncated most Arabic summaries. Mamba scores below 1.7/5 on faithfulness in both languages, so its low energy per token does not come with usable output.
- **Quantization.**
  - NF4 does not break any model on the 200-item benchmark (within about 1.7 SE of BF16).
  - On H1, keeping the Mamba branch in BF16 under NF4 gives 17.4% lower token-level KL than uniform NF4 (0.091 vs 0.110). This is "lower on average", not a significance result, and the perplexity difference is not significant. It costs 1,866 MiB more weights and is no faster (about 12% more energy per token) under eager bitsandbytes.
  - Online FP8 in vLLM erases H1's end-to-end lead at 8K (1.51 vs 1.52-1.57 J/token). Keeping H1's Mamba mixer in BF16 under FP8 lowers perplexity drift from +2.05% to +1.31% (suggestive, not significant) for +1.08 GiB and 11% slower single-stream decode.
  - TII's official 4-bit Falcon3-7B checkpoints are close to H1 FP8 in decode energy (0.35-0.37 vs 0.31-0.37 J/token) at +5.3-5.6% perplexity (H1 FP8: +1.3-2.1%). TII's H1 GPTQ checkpoints cannot be served on vLLM 0.32.
- **Practical tip (24 GB).** On vLLM 0.32 a hybrid needs `max_num_seqs` no higher than its number of Mamba cache blocks (58 for H1 at 16K, `gpu_memory_utilization=0.92`), or the engine will not start.

![Phase 1 crossover: HF eager context sweep](results/plots/benchmark_crossover_charts.png)

*Figure 1: HF eager BF16 context sweep, 512 to 16K, n=5. (a) decode tok/s, (b) persistent state vs peak prefill VRAM, (c) energy per token, (d) TTFT.*

### Single stream at 8K context (batch 1, n=5, mean ± std)

| Model | HF eager tok/s | vLLM tok/s | HF eager J/tok | vLLM J/tok | State @ 16K (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Falcon3-7B | 14.19 ± 0.03 | 16.55 ± 0.02 | 5.074 | 4.348 | 1,792 |
| Falcon3-Mamba-7B | 9.51 ± 0.06 | 17.27 ± 0.01 | 7.035 | 4.152 | 20 |
| Falcon-H1-7B | 8.96 ± 0.03 | 16.15 ± 0.05 | 7.676 | 4.450 | 771 |

Total J/tok (including idle power) is the primary energy metric, because container idle power varied from 13.5 to 35.4 W. Full context sweeps, the quantization table (weights, KL, accuracy per recipe) and MBU are in [`results/RESULTS.md`](results/RESULTS.md) and the paper.

### Batched serving, 8K context (vLLM 0.32.0, each model at its best batch within capacity)

| | Falcon3-7B | Falcon-H1-7B | Falcon3-Mamba-7B |
| :--- | ---: | ---: | ---: |
| Capacity (concurrent sequences) | 5.45 | 10.1 | 302 |
| Decode J/token | 1.137 (B=5) | 0.628 (B=10) | 0.048 (B=256) |
| End-to-end J/token | 2.46 | 2.13 | 2.04 |

At the same batch size the two attention models are within 0-7% (8K, B=4: 1.286 vs 1.252 J/token). Batched numbers use one workload shape (synthetic prompts, all requests at once); see [Limitations](#limitations).

![Phase 2 batched serving](results/plots/phase2_batching_charts.png)

*Figure 2: decode throughput and J/token vs batch size, capacity, and decode-only vs end-to-end energy.*

### Same FLORES+ content, energy per ~16K-character document (J, n=3)

| | Falcon3-7B | Falcon-H1-7B | Falcon3-Mamba-7B |
| :--- | ---: | ---: | ---: |
| English | 179 | 149 | 173 |
| Arabic | 502 | 166 | 586 |

Summary quality (LLM judge Qwen2.5-72B-Instruct-AWQ, 1-5, single judge, no human check; caveats in the paper):

| Faithfulness / coverage | English | Arabic |
| :--- | ---: | ---: |
| Falcon3-7B | 4.00 / 3.12 | 3.03 / 1.34 |
| Falcon-H1-7B | 4.38 / 3.50 | 3.56 / 2.75 |
| Falcon3-Mamba-7B | 1.62 / 1.53 | 1.19 / 1.09 |

H1 leads clearly only on Arabic coverage; its Arabic faithfulness lead is within about 1.6 SE, Falcon3-7B scores higher on Arabic fluency, and 11 of H1's 32 Arabic summaries drift into English. The 384-token cap leaves ~490 Arabic characters for Falcon3-7B (about 1,800 in English) and cut off 97% of H1's Arabic summaries.

### Mixed Arabic-English documents (Phase 3, not in the paper)

Same FLORES+ sentences as above, but each sentence is taken in Arabic or English so that 0-100% of a ~16K-character document is Arabic (n=3, 12 documents, 128 generated tokens; interleaved layout, block layout within 1.5% on token counts).

| Arabic share | Falcon3-7B | Falcon3-Mamba-7B | Falcon-H1-7B | Falcon3 / H1 |
| :--- | ---: | ---: | ---: | ---: |
| 0% | 172 J | 165 J | 152 J | 1.14x |
| 25% | 230 J | 261 J | 156 J | 1.47x |
| 50% | 332 J | 359 J | 161 J | 2.06x |
| 75% | 433 J | 459 J | 165 J | 2.62x |
| 100% | 494 J | 552 J | 169 J | 2.93x |

Energy tracks the prompt token count, which grows almost linearly with the Arabic share (H1 tokenizer +18% from English to Arabic, Falcon3-7B 3.3x, Falcon3-Mamba-7B 4.3x). The 0% and 100% rows reproduce the table above within -6% to +2%. Limits: sentence-level mixing, not code-switching inside a sentence; decode length is fixed, so summary quality is not measured. Data: `results/phase3/e3m_mixed_content.json`, `data/parallel_prompts/mixed_token_counts.json`.

### Tail latency under Poisson arrivals (Phase 3, not in the paper)

Requests of 2K or 8K input tokens (128 output) arrive as an open-loop Poisson stream at five rates per context, set as 0.5-1.3x Falcon3-7B's measured saturation so all models face the same traffic. 192 requests per point at 2K (3 repeats) and 80 at 8K (2 repeats); latency is measured client-side from each request's scheduled arrival.

| 8K input, arrival rate (req/s) | 0.11 | 0.165 | 0.198 | 0.242 | 0.286 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TTFT p95, Falcon3-7B (s) | 4.6 | 22.6 | 34.0 | 36.0 | 56.4 |
| TTFT p95, Falcon-H1-7B (s) | 5.2 | 13.0 | 16.9 | 26.0 | 35.4 |
| TPOT p95, Falcon3-7B / H1 (ms) | 152 / 180 | 157 / 276 | 156 / 279 | 156 / 267 | 157 / 280 |
| End-to-end p95, Falcon3-7B / H1 (s) | 21.9 / 25.5 | 41.1 / 41.6 | 50.9 / 51.5 | 48.1 / 52.4 | 73.3 / 62.1 |

![Phase 3 latency](results/plots/phase3_latency.png)

*Figure 3: p95 TTFT, p95 TPOT and energy per token over the run window vs arrival rate (top 2K, bottom 8K).*

- Burst saturation (req/s): 2K 0.862 / 0.745 / 0.813 and 8K 0.220 / 0.264 / 0.253 for Falcon3-7B / Falcon3-Mamba-7B / H1, matching the paper's end-to-end gaps.
- At 8K, H1 queues 25-50% less near saturation (the capacity effect), but its p95 time per output token is about 1.8x higher because it batches more sequences, so end-to-end p95 is about equal until overload. At 2K Falcon3-7B has the lowest tails at every load.
- Falcon3-Mamba-7B has the worst tails (8K TPOT p95 0.5-1.0 s, end-to-end p95 up to 139 s).
- Energy per token over the window (idle gaps included) falls from about 4.9 to 2.4 J at 8K as load rises, and the three models stay within about 0-11% of each other.
- Limits: the 8K curves are noisy (80 requests per point; some are not monotonic), rates above saturation give finite-run numbers that depend on the request count, prompts are synthetic with fixed 128-token outputs, one container per model, TTFT is client-side. Data: `results/phase3/e5_latency*.json`.

## Repository layout

```text
paper/                      Paper (.tex, .pdf), arXiv abstract, figure copies
results/
  RESULTS.md                Consolidated numbers (single source of truth)
  DATASET_CARD.md           Hugging Face dataset card and schema
  benchmark_*.json          Phase 1: crossover, quant-ablation, vLLM-vs-eager (n=5), smoke
  raw_50hz_*_traces.json    50 Hz NVML power traces
  phase2/                   Phase 2 / 2b: capacity, batching, Arabic/English, FP8, profiler, 4-bit
  phase3/                   Phase 3: mixed Arabic-English energy per document
  plots/                    Figures (PNG and PDF)
  private/                  Generated summaries (gitignored, never published)
data/parallel_prompts/      FLORES+ manifest: sentence IDs and counts only, no text
src/
  modal_benchmark.py        Phase 1 HF eager: crossover, quant-ablation, smoke (modes)
  modal_vllm_benchmark.py   Phase 1 vLLM CUDA-graph benchmark
  modal_vllm_batching.py    Phase 2: capacity, batching, Arabic/English, FP8, 4-bit, judge (stages)
  mixed_language_tokens.py  Phase 3: token counts for mixed Arabic-English documents (CPU)
  modal_eager_profiler.py   Phase 2: torch.profiler trace of eager decode
  modal_ttft_rerun.py       H1 TTFT re-run with per-trial values
  build_parallel_prompt_set.py  Builds the FLORES+ manifest (text stays local)
  vllm_energy_mfu_profiler.py   Standalone NVML energy + roofline MBU/MFU profiler
  recompute_hf_roofline.py, recompute_mfu.py, analyze_*.py, plot_*.py, tokenizer_fertility.py
  run_modal_cli.py          Modal CLI wrapper with DNS fallback
research_findings_log.md    Engineering notebook (design decisions, dead ends)
PHASE2_PLAN.md              Phase 2 experiment plan
CITATION.cff, LICENSE, pyproject.toml, requirements.txt
```

## Reproduce

Runs execute on Modal serverless L4 GPUs. Exact versions are in the paper's reproducibility table: Phase 1 HF eager uses CUDA 12.4, `torch==2.5.1+cu124`, `transformers==4.57.6`, `bitsandbytes==0.50.2`; vLLM runs use `vllm==0.32.0`, `torch==2.13.0+cu130`, `transformers==5.19.0`. Pinned model revisions are also listed in `results/RESULTS.md` section 0. The HF eager and vLLM runs used different software stacks, so the engine comparison also varies the stack.

```bash
pip install -r requirements.txt
modal secret create huggingface-secret HF_TOKEN=$HF_TOKEN

# Phase 1 (results/benchmark_*.json)
python src/run_modal_cli.py run src/modal_benchmark.py --mode smoke           # 1B/1.5B validation
python src/run_modal_cli.py run src/modal_benchmark.py --mode crossover       # HF eager BF16, 512-16K
python src/run_modal_cli.py run src/modal_benchmark.py --mode quant-ablation  # bf16 / int4_uniform / int4_mixed_ssm
python src/run_modal_cli.py run src/modal_vllm_benchmark.py                   # vLLM CUDA graphs vs eager
python src/recompute_hf_roofline.py                                           # analytical MBU/MFU
python src/plot_results.py results/benchmark_crossover.json                   # also quant-ablation, vllm_mfu

# Phase 2 / 2b (results/phase2/); stages run in this order
for s in smoke capacity sweep mamba_ext diff followup mamba_long content fp8 capsens int4 int4h1 summaries judge; do
  modal run src/modal_vllm_batching.py --stage $s
done
python src/mixed_language_tokens.py              # Phase 3 token counts (CPU, needs HF_TOKEN for FLORES+)
modal run src/modal_vllm_batching.py --stage mixed   # Phase 3 energy per mixed document
modal run src/modal_vllm_batching.py --stage latency-cal && modal run src/modal_vllm_batching.py --stage latency
python src/analyze_latency.py                    # Phase 3 tail latency table and figure
modal run src/modal_eager_profiler.py            # eager profiler traces
modal run src/modal_ttft_rerun.py::ttft_rerun    # H1 TTFT re-run
python src/analyze_eager_traces.py && python src/analyze_phase2b.py && python src/plot_phase2.py
```

The Arabic/English stages (`content`, `summaries`, `judge`) rebuild documents from FLORES+ at run time. FLORES+ (`openlanguagedata/flores_plus`) is gated: accept its terms on Hugging Face and use a token with access.

### Profiler

[`src/vllm_energy_mfu_profiler.py`](src/vllm_energy_mfu_profiler.py) samples NVML board power at 50 Hz, reads the hardware energy counter, and computes analytical MBU/MFU for Transformer, Mamba and Falcon-H1 configs. Minimal use, mirroring `src/modal_vllm_benchmark.py`:

```python
from transformers import AutoConfig
from vllm_energy_mfu_profiler import VLLMEnergyMFUProfiler, build_architecture_profile

model_id = "tiiuae/Falcon-H1-7B-Instruct"
weights_bytes = int(14477.3 * 1024**2)   # static weights, measured after loading
arch = build_architecture_profile(model_id, AutoConfig.from_pretrained(model_id), weights_bytes, precision="bf16")

profiler = VLLMEnergyMFUProfiler(device_index=0, poll_interval_s=0.02)
profiler.calibrate_idle_floor(duration_s=2.0)         # before loading the model

# ... create your vLLM LLM here (hybrids: keep max_num_seqs <= Mamba cache blocks) ...
profiler.start()
# ... llm.generate(...) for decode_tokens tokens ...
raw = profiler.stop_raw()
report = profiler.compute_report(raw, arch, weights_bytes, engine="vllm_cudagraph",
                                 precision="bf16", context_length=8192, decode_tokens=127)
print(report.to_dict())
```

## Limitations

- Phase 1 is batch size 1. Batched results use one workload shape (synthetic token-ID prompts, all requests at once, equal lengths, one prefill per scheduler step), measure steady-state decode rather than latency under realistic arrivals (the Phase 3 section above adds a limited open-loop latency test), and have within-container standard deviations only; across containers large-batch throughput moved by up to ~9%.
- The HF eager and vLLM runs used different software stacks (see Reproduce). The launch-overhead attribution rests on a profiler trace from a host slower than Phase 1's, so the exact idle share is host-dependent; `torch.compile` was not tested.
- MBU is an analytical estimate from weight and state bytes, not a hardware counter. The 200-item benchmark has a binomial SE of 1.7-3.5% and detects functional breakage, not small differences; KL on the 24-passage corpus is the primary sensitivity metric.
- Summary quality is one LLM judge, no human validation, Modern Standard Arabic news text built from concatenated unrelated sentences, and a 384-token cap that disadvantages Arabic. Dialectal Arabic is not tested.

## Data and licensing

- Code and this repository: Apache-2.0 ([`LICENSE`](LICENSE)). Telemetry dataset: see the [dataset card](results/DATASET_CARD.md).
- The Falcon models are used under TII's Falcon licenses and the judge model under the Qwen license.
- **FLORES+ text is never redistributed.** Arabic/English documents come from [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) (CC BY-SA 4.0, derived from FLORES-200), rebuilt at run time from a manifest of sentence IDs. Model-generated summaries stay local in `results/private/` (gitignored), and only numeric scores are published.

## Citation

If you use this work, please cite the draft below (or see [`CITATION.cff`](CITATION.cff)).

```bibtex
@techreport{ibrahim2026falcon7bcrossover,
  title       = {Where Does the Hybrid Pay Off? Single-Stream, Batched, and Arabic Inference Efficiency of Falcon3-7B, Falcon3-Mamba-7B, and Falcon-H1-7B on One NVIDIA L4},
  author      = {Ibrahim, Harith},
  year        = {2026},
  institution = {Independent Research},
  url         = {https://github.com/HarithSami/falcon-hybrid-crossover-benchmark}
}
```
