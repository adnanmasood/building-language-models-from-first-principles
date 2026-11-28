import hashlib
import re
# Illustrative standalone check on synthetic strings, not the full production runner.
def document_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
def ngram_hashes(text: str, n: int = 13) -> set[bytes]:
    words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
    if len(words) < n:
        return set()
    return {
        hashlib.sha256("\x00".join(words[i : i + n]).encode("utf-8")).digest()
        for i in range(len(words) - n + 1)
    }
benchmark = (
    "a bright yellow bus stops near the quiet library corner "
    "while students walk through the rain"
)
exact_copy = benchmark
embedded_copy = (
    "Blog note: A bright yellow bus stops near the quiet library corner "
    "while students walk through the rain today."
)
paraphrase = (
    "A yellow school coach halts beside the silent bookshop "
    "while pupils stroll in a downpour."
)
bench_hash = document_hash(benchmark)
bench_grams = ngram_hashes(benchmark, n=13)
assert len(bench_grams) == 4
for name, doc in [
    ("exact_copy", exact_copy),
    ("embedded_copy", embedded_copy),
    ("paraphrase", paraphrase),
]:
    exact_hit = document_hash(doc) == bench_hash
    window_hits = len(ngram_hashes(doc, n=13) & bench_grams)
    print(f"{name:14s} exact_hash={exact_hit}  shared_13grams={window_hits}")
