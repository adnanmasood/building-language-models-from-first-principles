"""Distinct-n diversity within samples; never form n-grams across samples."""
from collections import Counter


def distinct_n(samples: list[str], n: int = 2, *, unit: str = "word") -> dict:
    if n < 1 or unit not in {"word", "character"}:
        raise ValueError("positive n and word/character unit required")
    counts = Counter()
    per_sample = []
    for text in samples:
        tokens = text.split() if unit == "word" else list(text)
        grams = [tuple(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))]
        counts.update(grams)
        per_sample.append({"tokens": len(tokens), "ngrams": len(grams),
                           "distinct_n": len(set(grams)) / len(grams) if grams else None})
    total = sum(counts.values())
    return {"n": n, "unit": unit, "tokenization": "whitespace, punctuation retained" if unit == "word" else "Unicode code points",
            "unique_ngrams": len(counts), "total_ngrams": total,
            "distinct_n": len(counts) / total if total else None, "per_sample": per_sample}
