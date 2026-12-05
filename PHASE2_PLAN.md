# Phase 2 Plan: Batched Serving & Content-Matched Arabic Energy

**Status (2026-12-05):** E0-E4 done. E0-E2 independently reviewed; E2b decode re-measure; E3 content-matched EN/AR (log §2.6); E4 online FP8 + eager profiler control (log §2.7). Headline points repeated in a second container; MFU query-head bug fixed. Results: [research_findings_log.md §2.3-2.7](research_findings_log.md), [results/RESULTS.md §3b](results/RESULTS.md) · **Hardware:** same NVIDIA L4 (24 GB) on Modal · **Builds on:** `results/benchmark_vllm_mfu.json`, [research_findings_log.md §2.2](research_findings_log.md)

## Why

Phase 1 ran everything at batch size 1. In that regime all three models are memory-bound (MBU ~84–88%) and power-capped (~72 W of a 72 W TDP), so they land within ~7% of each other on J/token. That is the regime where the architectures differ *least*. Their real difference is the amount of state held per sequence, and that only matters once several sequences share the GPU. Phase 2 measures that regime, then repeats it with real Arabic/English text so the comparison counts the same *content* rather than the same number of tokens.

## Questions

1. **Capacity:** how many concurrent sequences fit on one L4 at 2K / 8K / 16K context, per model?
2. **Efficiency vs. batch:** how do aggregate tok/s and J/token change from B=1 up to each model's capacity limit?
3. **Content-matched cost:** for the *same* Arabic (and English) documents, what does each model spend in prefill energy, decode energy per generated character, and concurrent capacity?

## Pre-registered predictions

These come from the analytical state sizes already in the profiler. Free memory ≈ 0.92 × 22.5 GiB − weights − ~1 GiB for activations and CUDA graphs, which leaves ~5.7–6.3 GiB for state.

| Model | State/seq @ 2K | State/seq @ 8K | Predicted max B @ 2K | Predicted max B @ 8K |
|---|---:|---:|---:|---:|
| Falcon3-7B | 224 MiB | 896 MiB | ~26 | ~6 |
| Falcon-H1-7B | 155 MiB | 419 MiB | ~36 | ~13 |
| Falcon3-Mamba-7B | 20 MiB | 20 MiB | compute-bound, not memory-bound | same |

- **P1:** at 8K, H1 fits ≥1.8x as many sequences as Falcon3-7B. If vLLM's own reported max concurrency comes in well below this, check the hybrid allocator's page padding (vLLM aligns Mamba state pages to attention block size) before blaming the model.
- **P2:** J/token falls roughly as 1/B while decoding stays memory-bound, so at a fixed context each model's best J/token is set by its max B. H1 should beat Falcon3-7B at ≥8K and tie at 2K.
- **P3:** content-matched Arabic widens the H1 advantage by roughly the 2.9x token ratio (fewer tokens to prefill, smaller state per document, more documents per GPU).

Results are reported as found, whether or not they match.

## Experiments

### E0: Environment lock and smoke test ✅ done (B=1 within 2% of Phase 1)
- Pin `vllm==0.32.0` in `vllm_image`. It is currently `vllm>=0.8.5`, which silently pulled 0.32.0 / torch 2.13 / CUDA 13.0 in Phase 1. Re-check whether the FlashInfer `--compress-mode` patch and `VLLM_USE_FLASHINFER_SAMPLER=0` are still needed on that image.
- Smoke: H1 only, 2K, B ∈ {1, 8}, n=1. Confirm B=1 reproduces Phase 1 (16.42 tok/s, 4.39 J/tok at 2K) within ~2%.

### E1: Capacity probe ✅ done (P1 holds: H1/Falcon3 = 1.86x at 8K, 2.35x at 16K)
- For each model × context ∈ {2K, 8K, 16K}: init vLLM with `max_model_len = ctx + 192` and record vLLM's logged KV/state cache size and "maximum concurrency" figure, plus `torch.cuda.mem_get_info()` after init.
- Output: `results/benchmark_vllm_capacity.json`. This is the measured version of the table above.

### E2: Batching sweep ✅ done (P2 holds on decode-only energy; end-to-end gap is smaller, see log §2.4)
- Models: all three. Context: 2K and 8K (16K for Falcon3-7B and H1 only). Decode: 128 tokens, `ignore_eos`, greedy. n=5 trials with distinct synthetic token IDs per trial and per sequence (prefix caching off, as in Phase 1).
- B ∈ {1, 2, 4, 8, 16, 32, 64}, capped at each model's E1 capacity. One engine per (model, context) with `max_num_seqs = min(64, capacity)`; vary submitted B ≤ that.
- Per point: batch prefill time (B prompts, `max_tokens=1`), then the full run under the NVML profiler. Decode window = total − prefill, as in Phase 1.
  - **Throughput:** aggregate decode tok/s, per-sequence TPOT.
  - **Energy:** J/token (total and dynamic).
  - **Power and memory:** mean/peak W, peak VRAM.
  - **Utilization:** MBU/MFU via `compute_report(batch_size=B)`, which is already supported.
- **Validity check:** ~~preemption counter~~. E1 showed vLLM v1 queues over-capacity requests instead of preempting them, so the counter stays 0. Instead, include one B just above each model's E1 capacity and confirm aggregate tok/s saturates there; report only B <= floor(capacity) in the efficiency curves.
- **Engine settings:** hold `max_num_batched_tokens` fixed across contexts (E1 showed it shrinks the KV pool as `max_model_len` grows). Use `max_num_seqs <= 58` for H1 at 16K.
- Also fixes the Table 1 TODO. Do 3 warmup generations at each new context before timing (Phase 1 did one 128-token warmup), then re-check H1 TTFT at 512 and 4096. (Done 2026-12-06 with the Phase 1 function and per-trial logging instead: trial 1 is the cold-shape spike; log §2.8.)

### E2b: Fixes from the independent review (2026-12-05), before publishing
- [x] **Re-measure decode by differencing decode lengths** (done 2026-12-05, log §2.5; Mamba 8K B=128/256 re-run as separate jobs, `e2b_followup.json`) (run `max_tokens` = 128 and 64 on the same prompts; decode rate = extra tokens / extra time). This cancels prefill and the piggybacked decode during prefill. Required before quoting Mamba at B >= 32. Same GPU cost as E2.
- [x] **Report end-to-end J/request next to decode-only** everywhere (log §2.4, plot, RESULTS.md §3b, paper Table phase2).
- [x] fit+1 points added in E2b: capacity confirmed exactly (Falcon3 2K fits 23, not 22).
- [x] Repeat the headline points (H1 8K B=10, Falcon3 8K B=5) in a second container: within 0.4–1.6% (log §2.7).
- [x] Optional, done 2026-12-06 (log §2.8): throughput-vs-TPOT plot; capacity sensitivity at `gpu_memory_utilization` 0.90/0.94 (`max_num_batched_tokens` fixed at `max_model_len`).
- [x] Phase 2b (2026-12-06, log §2.8): H1 TTFT re-run with per-trial values; TII official GPTQ/AWQ 4-bit (Falcon3 only, H1 GPTQ not servable on vLLM 0.32); LLM-judge summary quality on E3 documents.
- [x] Fix MFU attention FLOPs to use query heads, not KV heads; stored MFU recomputed (`src/recompute_mfu.py`).
- E3 data rule: FLORES+ text must not be redistributed publicly. Commit only sentence IDs, character counts and token counts, and rebuild prompts at run time with the HF token.

### E3: Content-matched EN/AR prompt set ✅ done (H1 3.0x lower J/doc than Falcon3-7B on ~16K-char Arabic docs)
- **Source:** a parallel EN/AR corpus, so both languages carry identical content. First choice is FLORES+ (`openlanguagedata/flores_plus`, dev + devtest, CC BY-SA 4.0; it's gated, so you'd accept the terms on HF once). Fallback is the UN Parallel Corpus.
- **Build** (`src/build_parallel_prompt_set.py`): concatenate aligned sentences into documents at matched character lengths, ~4K and ~16K Arabic characters, with the English documents built from the same sentence IDs. 20 documents per length per language. Store the doc IDs, character counts and per-tokenizer token counts.
- **Runs:**
  - Feed real text to vLLM at B=1 and at each model's capacity for that document length.
  - The task is a fixed instruction ("summarize in the same language") with `max_tokens=128` and `ignore_eos`.
  - Record prefill J per 1K input chars, decode J per generated char (decode energy / characters actually produced), and documents per GPU.
- Report token-matched (E2) and content-matched (E3) side by side. They answer different questions: architecture-fair vs. deployment-fair.

### E4 (Phase 2b): stretch items — done 2026-12-05, see log §2.7 (online FP8 via `quantization_config.ignore` instead of llm-compressor; profiler trace instead of torch.compile)
- **FP8 with the Mamba branch protected:** L4 (Ada) supports FP8 W8A8. vLLM's online `quantization="fp8"` would also quantize the Mamba linear layers, so this needs a pre-quantized checkpoint built with llm-compressor and `ignore=["re:.*mamba.*", "lm_head"]`. Compare uniform FP8, protected FP8 and BF16 on the Phase 1 KL/PPL suite plus E2 throughput.
- **Overhead attribution control:** a `torch.profiler` trace of HF-eager H1 decode (launch-gap share), and/or `torch.compile(mode="reduce-overhead")` on the same stack. This closes the softened causal claim in the paper's Section 6.

## Deliverables

- [x] `src/modal_vllm_batching.py` (E0–E4b, summaries, judge), forked from `src/modal_vllm_benchmark.py`, which keeps the profiler and trace export
- [x] `src/build_parallel_prompt_set.py` + `data/parallel_prompts/` (E3)
- [x] Results under `results/phase2/` (names differ from this plan: `e1_capacity.json`, `e2*_*.json`, `e3_content_matched.json`, `e4*.json`, `e3b_summary_scores.json`), raw 50 Hz traces in `e2_batching_traces.json`
- [x] Plots: tok/s vs. B, J/token vs. B (one panel per context), capacity bar chart, EN vs. AR J/char
- [x] `results/RESULTS.md` Phase 2 section; paper Phase 2 section. [ ] HF dataset update (after review)
- [ ] Follow-up comment on [HF Discussion #4](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/discussions/4) with the batching and Arabic results (answers the batching question to the TII team and closes the loop with usmanbilytica)

## Order and budget

| Step | GPU time (est.) |
|---|---:|
| E0 lock + smoke | ~0.3 h |
| E1 capacity probe | ~0.5 h |
| E2 batching sweep | ~4–5 h |
| E3 content-matched EN/AR | ~2 h |
| **Total (Phase 2a)** | **~7–8 L4-hours** |

At Modal's L4 pricing that is on the order of $10. Confirm the current rate before launching. Each (model, context) runs as its own Modal function call, under the 1 h timeout, and the three models can run in parallel containers.

## Risks

- **vLLM version drift:** pinning (E0) handles this. Don't upgrade mid-phase.
- **Mamba state pre-allocation scales with `max_num_seqs`:** large values OOM, which is the Phase 1 finding. Cap `max_num_seqs` at E1's measured capacity, not at 256.
- **Power cap at 72 W:** J/token gains at high B come from throughput, not lower power. Report mean W per point so this stays visible.
- **Mamba's lower accuracy:** Phase 1 had Mamba at 50% vs. 90% for H1 on the 200-item suite. Its throughput wins need that context. Quality is not re-measured in Phase 2a.
