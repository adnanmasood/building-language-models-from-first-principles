"""Exact document duplicates and normalized n-gram overlap signals.

The index is built over evaluation documents, then training documents stream
through it. Overlap is evidence to inspect, not automatic proof of memorization.
"""
import hashlib
import re
from collections import defaultdict


def document_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ngram_hashes(text: str, n: int = 13) -> set[bytes]:
    if n < 1:
        raise ValueError("n must be positive")
    words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
    return {hashlib.sha256("\x00".join(words[i:i + n]).encode("utf-8")).digest()
            for i in range(max(0, len(words) - n + 1))}


def audit_contamination(training_documents, evaluation_documents: dict[str, str], *, n: int = 13,
                        max_examples: int = 5) -> dict:
    if not evaluation_documents or n < 1 or max_examples < 0:
        raise ValueError("provide evaluation documents, positive n, and nonnegative max_examples")
    inverse, exact = defaultdict(set), defaultdict(set)
    grams_by_id = {}
    for name, text in evaluation_documents.items():
        grams_by_id[name] = ngram_hashes(text, n)
        exact[document_hash(text)].add(name)
        for gram in grams_by_id[name]:
            inverse[gram].add(name)
    matches, exact_matches, examples = defaultdict(set), defaultdict(int), defaultdict(list)
    documents_scanned = 0
    for index, text in enumerate(training_documents):
        documents_scanned += 1
        exact_names = exact.get(document_hash(text), set())
        for name in exact_names:
            exact_matches[name] += 1
        touched = set(exact_names)
        for gram in ngram_hashes(text, n):
            for name in inverse.get(gram, ()):
                matches[name].add(gram); touched.add(name)
        for name in touched:
            if len(examples[name]) < max_examples:
                examples[name].append({"training_document_index": index,
                                       "exact_document_match": name in exact_names})
    records = [{"evaluation_id": name, "evaluation_sha256": document_hash(text),
                "evaluation_ngrams": len(grams_by_id[name]), "matching_ngrams": len(matches[name]),
                "overlap_fraction": len(matches[name]) / len(grams_by_id[name]) if grams_by_id[name] else None,
                "exact_document_matches": exact_matches[name], "examples": examples[name]}
               for name, text in evaluation_documents.items()]
    return {"n": n, "normalization": "Unicode word tokens, casefold, punctuation excluded; no cross-document ngrams",
            "documents_scanned": documents_scanned, "exact_duplicate_pairs": sum(exact_matches.values()),
            "evaluation_documents_with_overlap": sum(x["matching_ngrams"] > 0 for x in records),
            "interpretation": "overlap screening; absence does not exclude semantic overlap or every form of contamination",
            "records": records}
