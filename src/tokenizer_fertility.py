"""English vs. Arabic tokenizer fertility on the 24-passage quality corpus.

Splits EVAL_QUALITY_CORPUS (src/modal_benchmark.py) into English and Arabic
passages and counts tokens per Falcon tokenizer, using the same
truncation=True, max_length=1024 settings as the quality evaluation.
Totals minus one BOS per passage reproduce the published eval_tokens_count
(3,751 / 4,511 / 2,179). Needs only `transformers` (no torch / GPU).

Usage: python src/tokenizer_fertility.py
"""
import ast
import re
from pathlib import Path

from transformers import AutoTokenizer

MODELS = [
    "tiiuae/Falcon3-7B-Instruct",
    "tiiuae/Falcon3-Mamba-7B-Instruct",
    "tiiuae/Falcon-H1-7B-Instruct",
]


def load_corpus():
    src = (Path(__file__).parent / "modal_benchmark.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EVAL_QUALITY_CORPUS":
            return ast.literal_eval(node.value)
    raise RuntimeError("EVAL_QUALITY_CORPUS not found")


def main():
    corpus = load_corpus()
    ar = [p for p in corpus if re.search(r"[؀-ۿ]", p)]
    en = [p for p in corpus if p not in ar]
    en_chars, ar_chars = sum(map(len, en)), sum(map(len, ar))
    print(f"passages: en={len(en)} ar={len(ar)}  chars: en={en_chars} ar={ar_chars}")
    for name in MODELS:
        tok = AutoTokenizer.from_pretrained(name)

        def count(ps):
            return sum(len(tok(p, truncation=True, max_length=1024)["input_ids"]) for p in ps)

        e, a = count(en), count(ar)
        print(
            f"{name}: en={e} ar={a} total={e + a} "
            f"en_chars/tok={en_chars / e:.2f} ar_chars/tok={ar_chars / a:.2f}"
        )


if __name__ == "__main__":
    main()
