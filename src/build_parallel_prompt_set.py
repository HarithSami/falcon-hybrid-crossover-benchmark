"""E3: content-matched English/Arabic prompt set from FLORES+ (parallel sentences).

FLORES+ (openlanguagedata/flores_plus, CC BY-SA 4.0) is gated: accept its terms
on Hugging Face and set HF_TOKEN. Its terms ask that the text is not
redistributed publicly, so this script commits ONLY a manifest (sentence IDs,
character counts, per-tokenizer token counts) to data/parallel_prompts/.
`load_documents()` rebuilds the text from the manifest at run time.

Each document concatenates consecutive aligned sentences (dev then devtest)
until the Arabic side reaches the target character count; the English document
uses exactly the same sentence IDs, so both carry identical content.
Groups: ar4k (20 docs, >= 4,000 Arabic chars), ar16k (12 docs, >= 16,000).
Documents are disjoint within a group; the two groups may share sentences.

Usage: python src/build_parallel_prompt_set.py      (writes the manifest)
"""
import json
import os
from pathlib import Path

REPO = "openlanguagedata/flores_plus"
LANGS = {"ar": "arb_Arab", "en": "eng_Latn"}
SPLITS = ("dev", "devtest")
GROUPS = {"ar4k": (4000, 20), "ar16k": (16000, 12)}
TOKENIZERS = [
    "tiiuae/Falcon3-7B-Instruct",
    "tiiuae/Falcon3-Mamba-7B-Instruct",
    "tiiuae/Falcon-H1-7B-Instruct",
]
# Same instruction in each document's own language, appended after the text.
INSTRUCTION = {
    "ar": "\n\nلخّص النص السابق باللغة العربية.",
    "en": "\n\nSummarize the text above in English.",
}
MANIFEST = Path(__file__).resolve().parent.parent / "data" / "parallel_prompts" / "manifest.json"


def _load_sentences(token: str | None, cache_dir: str | None = None) -> dict[str, dict[tuple[str, int], str]]:
    from huggingface_hub import hf_hub_download

    out: dict[str, dict[tuple[str, int], str]] = {}
    for key, lang in LANGS.items():
        out[key] = {}
        for split in SPLITS:
            path = hf_hub_download(REPO, f"{split}/{lang}.jsonl", repo_type="dataset",
                                   token=token, cache_dir=cache_dir)
            with open(path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    out[key][(split, int(row["id"]))] = row["text"]
    return out


def _join(sents: list[str]) -> str:
    return " ".join(s.strip() for s in sents)


def load_documents(manifest: dict | None = None, token: str | None = None,
                   cache_dir: str | None = None) -> list[dict]:
    """Rebuild prompt text from the manifest. Returns one dict per (doc, language)."""
    manifest = manifest or json.loads(MANIFEST.read_text(encoding="utf-8"))
    sents = _load_sentences(token or os.environ.get("HF_TOKEN"), cache_dir)
    docs = []
    for d in manifest["documents"]:
        keys = [(k[0], int(k[1])) for k in d["sentence_keys"]]
        for lang in ("ar", "en"):
            text = _join([sents[lang][k] for k in keys])
            docs.append({"group": d["group"], "doc_idx": d["doc_idx"], "lang": lang,
                         "text": text, "prompt": text + INSTRUCTION[lang],
                         "chars": len(text)})
    return docs


def build_manifest() -> dict:
    from transformers import AutoTokenizer

    sents = _load_sentences(os.environ.get("HF_TOKEN"))
    keys = sorted(set(sents["ar"]) & set(sents["en"]), key=lambda k: (SPLITS.index(k[0]), k[1]))
    toks = {m: AutoTokenizer.from_pretrained(m) for m in TOKENIZERS}
    documents = []
    for group, (target, n_docs) in GROUPS.items():
        i = 0
        for doc_idx in range(n_docs):
            chosen: list[tuple[str, int]] = []
            while i < len(keys) and len(_join([sents["ar"][k] for k in chosen])) < target:
                chosen.append(keys[i])
                i += 1
            if len(_join([sents["ar"][k] for k in chosen])) < target:
                raise RuntimeError(f"ran out of sentences for {group} doc {doc_idx}")
            entry = {"group": group, "doc_idx": doc_idx,
                     "sentence_keys": [[s, n] for s, n in chosen], "n_sentences": len(chosen)}
            for lang in ("ar", "en"):
                text = _join([sents[lang][k] for k in chosen])
                prompt = text + INSTRUCTION[lang]
                entry[f"{lang}_chars"] = len(text)
                entry[f"{lang}_prompt_tokens"] = {m: len(t(prompt)["input_ids"]) for m, t in toks.items()}
            documents.append(entry)
    return {
        "source": f"{REPO} (dev + devtest), CC BY-SA 4.0; text not included, see load_documents()",
        "languages": LANGS,
        "groups": {g: {"min_ar_chars": t, "n_docs": n} for g, (t, n) in GROUPS.items()},
        "instruction": INSTRUCTION,
        "documents": documents,
    }


def main():
    man = build_manifest()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {MANIFEST}")
    for g in GROUPS:
        ds = [d for d in man["documents"] if d["group"] == g]
        print(f"\n{g}: {len(ds)} docs, mean AR chars {sum(d['ar_chars'] for d in ds)/len(ds):.0f}, "
              f"mean EN chars {sum(d['en_chars'] for d in ds)/len(ds):.0f}")
        for m in TOKENIZERS:
            ar = max(d["ar_prompt_tokens"][m] for d in ds)
            en = max(d["en_prompt_tokens"][m] for d in ds)
            ar_mean = sum(d["ar_prompt_tokens"][m] for d in ds) / len(ds)
            en_mean = sum(d["en_prompt_tokens"][m] for d in ds) / len(ds)
            print(f"  {m.split('/')[1]:28s} AR mean {ar_mean:7.0f} (max {ar})  EN mean {en_mean:7.0f} (max {en})")


if __name__ == "__main__":
    main()
