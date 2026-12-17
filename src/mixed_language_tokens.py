"""Mixed Arabic-English documents: token counts per Falcon tokenizer (CPU only).

Uses the same FLORES+ sentence IDs as the E3 content-matched set (ar16k group),
but picks each sentence in Arabic or English so that a document is a mixture of
the two languages while carrying the same content. Two mixing layouts:
  interleaved: Arabic sentences spread evenly through the document
  block:       first share*N sentences Arabic, the rest English
Counts the document text only (no instruction), BOS excluded, so the numbers
isolate the tokenizer. Writes counts only (no FLORES+ text) to
data/parallel_prompts/mixed_token_counts.json.

Needs HF_TOKEN with access to the gated FLORES+ dataset.
Usage: python src/mixed_language_tokens.py
"""
import json
import os
from pathlib import Path

from transformers import AutoTokenizer

from build_parallel_prompt_set import (MANIFEST, TOKENIZERS, _join,
                                       _load_sentences)

SHARES = [0.0, 0.25, 0.5, 0.75, 1.0]  # fraction of sentences in Arabic
GROUP = "ar16k"
OUT = MANIFEST.parent / "mixed_token_counts.json"


def arabic_mask(n: int, share: float, layout: str) -> list[bool]:
    """True where sentence i is Arabic; exactly round(share*n) Arabic sentences."""
    k = round(share * n)
    if layout == "block":
        return [i < k for i in range(n)]
    mask = [False] * n  # interleaved: place k Arabic sentences evenly
    for j in range(k):
        mask[min(n - 1, int((j + 0.5) * n / k))] = True
    assert sum(mask) == k
    return mask


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    sents = _load_sentences(os.environ.get("HF_TOKEN"))
    docs = [d for d in manifest["documents"] if d["group"] == GROUP]
    toks = {m: AutoTokenizer.from_pretrained(m) for m in TOKENIZERS}

    rows = []
    for layout in ("interleaved", "block"):
        for share in SHARES:
            acc = {m: [] for m in TOKENIZERS}
            chars = []
            for d in docs:
                keys = [(k[0], int(k[1])) for k in d["sentence_keys"]]
                mask = arabic_mask(len(keys), share, layout)
                text = _join([sents["ar" if a else "en"][k] for k, a in zip(keys, mask)])
                chars.append(len(text))
                for m, t in toks.items():
                    acc[m].append(len(t(text, add_special_tokens=False)["input_ids"]))
            rows.append({
                "layout": layout, "arabic_share": share, "n_docs": len(docs),
                "mean_chars": round(sum(chars) / len(chars)),
                "mean_tokens": {m: round(sum(v) / len(v), 1) for m, v in acc.items()},
            })

    # Pure endpoints (identical for both layouts) for the linear-interpolation check.
    pure = {s: next(r for r in rows if r["layout"] == "block" and r["arabic_share"] == s)["mean_tokens"]
            for s in (0.0, 1.0)}
    for r in rows:
        r["linear_prediction"] = {
            m: round(r["arabic_share"] * pure[1.0][m] + (1 - r["arabic_share"]) * pure[0.0][m], 1)
            for m in TOKENIZERS}
    OUT.write_text(json.dumps({"group": GROUP, "rows": rows}, indent=1), encoding="utf-8")

    print(f"{GROUP}: {len(docs)} docs; mean tokens per document (text only)\n")
    for m in TOKENIZERS:
        print(m.split("/")[1])
        print(f"  {'layout':12s} {'AR share':>8s} {'chars':>7s} {'tokens':>8s} {'linear':>8s} {'vs EN':>7s}")
        for r in rows:
            t = r["mean_tokens"][m]
            print(f"  {r['layout']:12s} {r['arabic_share']:8.2f} {r['mean_chars']:7d} {t:8.0f} "
                  f"{r['linear_prediction'][m]:8.0f} {t / pure[0.0][m]:6.2f}x")
        print()
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
