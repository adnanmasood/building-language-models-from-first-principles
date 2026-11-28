"""Check the independent GPT-2 BPE encoder on real documents and Unicode cases.

The public GPT-2 vocabulary/ranks are imported from tiktoken. Encoding executes
our BPE implementation. Corpus units are JSONL documents, not split paragraphs.
Run from the repository root; tiktoken may fetch its pinned public vocabulary.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import struct
import time

from drm.provenance import RunRecord, write_json
from drm.tokenizers.bpe import BPETokenizer


UNICODE_CASES = {
    "empty": "",
    "arabic_urdu_diacritics": "العَرَبِيَّة لغة جميلة؛ اردو: یہ ایک تجربہ ہے۔",
    "hebrew_and_bidi_isolates": "עברית \u2066English 123\u2069 العربية \u200f",
    "cjk_scripts": "中文测试 日本語の文章 한국어 문장",
    "indic_scripts": "नमस्ते दुनिया বাংলা ভাষা தமிழ் மொழி",
    "emoji_zwj_skin_tones": "👩🏽‍💻 👨‍👩‍👧‍👦 🧑🏿‍🚀",
    "emoji_flags_variation": "🇺🇸 🇵🇰 🇯🇵 ☀️ ☀ ❤ ❤️",
    "canonical_forms_preserved": "café cafe\u0301 Å A\u030a naïve nai\u0308ve",
    "combining_mark_sequences": "a\u0301\u0327\u0308 \u0301start क्‍ष",
    "nonascii_whitespace": "a\u00a0b\u202fc\u2003d\u2009e\u3000f",
    "line_endings_tabs": " leading\tspaces\r\n\r\nnext\n\t end   ",
    "zero_width_bom": "\ufeffBOM\u200bzero\u200cwidth\u200djoiner\u2060word",
    "ascii_latin1_controls": "".join(chr(codepoint) for codepoint in range(256)),
    "nonbmp_and_noncharacter": "𝄞 𐍈 𓀀 𠀀 \U0010ffff",
    "ordinary_special_token_text": "literal <|endoftext|> is ordinary text, twice: <|endoftext|>",
    "contractions_and_quotes": "can't won't I've I'd we're she'll CAN'T ‘quoted’ “double”",
    "mixed_numbers": "0123456789 ١٢٣٤٥ １２３４５ 1,234.50 −42 Ⅳ ½",
    "code_and_backslashes": "def f(x):\n\treturn '🙂\\n' + x  # 中文\nC:\\Users\\name",
    "long_repeated_piece": "a" * 513 + "🙂" * 17,
    "punctuation_spacing": "...!!!??? —–- ()[]{} <>= /\\  \n\n",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def token_fingerprint(ids):
    return hashlib.sha256(b"".join(struct.pack("<I", token) for token in ids)).hexdigest()


def compare_case(tokenizer, reference, text, **identity):
    row = {**identity, "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
           "unicode_codepoints": len(text), "utf8_bytes": len(text.encode("utf-8"))}
    try:
        expected = reference.encode_ordinary(text)
        actual = tokenizer.encode(text)
        ours_decoded = tokenizer.decode(actual)
        reference_decoded = reference.decode(expected, errors="strict")
        ours_from_reference = tokenizer.decode(expected)
        row.update(reference_tokens=len(expected), our_tokens=len(actual),
                   reference_token_ids_sha256=token_fingerprint(expected),
                   our_token_ids_sha256=token_fingerprint(actual),
                   encode_equal=actual == expected, our_roundtrip=ours_decoded == text,
                   reference_roundtrip=reference_decoded == text,
                   decode_reference_ids_equal=ours_from_reference == reference_decoded == text)
        row["passed"] = all(row[key] for key in ("encode_equal", "our_roundtrip",
                                                "reference_roundtrip", "decode_reference_ids_equal"))
        if actual != expected:
            row["first_token_mismatch"] = next((index for index, pair in enumerate(zip(actual, expected))
                                                if pair[0] != pair[1]), min(len(actual), len(expected)))
    except Exception as error:
        row.update(passed=False, error_type=type(error).__name__, error=str(error))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/tinystories/heldout/documents.jsonl"))
    parser.add_argument("--documents", type=int, default=1000)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/tiktoken"))
    parser.add_argument("--output", type=Path, default=Path("results/fidelity/tokenizer-parity.json"))
    args = parser.parse_args()
    if args.documents < 1:
        parser.error("--documents must be positive")
    corpus, total_documents = [], 0
    with args.input.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            document = json.loads(line)
            if not isinstance(document, dict) or not isinstance(document.get("text"), str):
                raise ValueError(f"line {line_number} is not a document with a string text field")
            if len(corpus) < args.documents:
                corpus.append((total_documents, line_number, document["text"]))
            total_documents += 1
    if len(corpus) < args.documents:
        raise ValueError(f"requested {args.documents} documents; only {total_documents} available")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TIKTOKEN_CACHE_DIR"] = str(args.cache_dir.resolve())
    import tiktoken
    reference = tiktoken.get_encoding("gpt2")
    tokenizer = BPETokenizer.from_gpt2()
    config = {"protocol": "independent BPE encoding versus tiktoken GPT-2 encode_ordinary; exact token IDs and strict UTF-8 roundtrips",
              "input": str(args.input), "input_sha256": sha256(args.input),
              "corpus_total_documents": total_documents, "selected_documents": args.documents,
              "selection": "first N nonblank JSONL documents in file order; no paragraph splitting or normalization",
              "unit": "document", "unicode_adversarial_cases": len(UNICODE_CASES),
              "tiktoken_version": importlib.metadata.version("tiktoken"),
              "regex_version": importlib.metadata.version("regex"),
              "cache_dir": str(args.cache_dir), "quality_benchmark": False,
              "vocabulary_source": "public GPT-2 byte vocabulary/ranks imported from tiktoken; encoding algorithm is DRM's own implementation"}
    run = RunRecord(Path.cwd(), 7, "fidelity", config)
    start = time.perf_counter()
    corpus_records = [compare_case(tokenizer, reference, text, document_index=index,
                                   jsonl_line_1based=line_number)
                      for index, line_number, text in corpus]
    unicode_records = [compare_case(tokenizer, reference, text, case=name, input=text)
                       for name, text in UNICODE_CASES.items()]
    selected_digest = hashlib.sha256()
    for _, _, text in corpus:
        raw = text.encode("utf-8")
        selected_digest.update(len(raw).to_bytes(8, "big")); selected_digest.update(raw)
    records = corpus_records + unicode_records
    failures = [record for record in records if not record["passed"]]
    metrics = run.finish({"all_passed": not failures, "quality_benchmark": False,
        "protocol": config, "corpus_documents_checked": len(corpus_records),
        "corpus_documents_passed": sum(row["passed"] for row in corpus_records),
        "unicode_cases_checked": len(unicode_records),
        "unicode_cases_passed": sum(row["passed"] for row in unicode_records),
        "encode_mismatches": sum(row.get("encode_equal") is False for row in records),
        "roundtrip_failures": sum(any(row.get(key) is False for key in
            ("our_roundtrip", "reference_roundtrip", "decode_reference_ids_equal")) for row in records),
        "exceptions": sum("error" in row for row in records),
        "corpus_raw_utf8_bytes": sum(row["utf8_bytes"] for row in corpus_records),
        "corpus_reference_tokens": sum(row.get("reference_tokens", 0) for row in corpus_records),
        "selected_documents_sha256": selected_digest.hexdigest(),
        "public_vocabulary_cache_files": {path.name: sha256(path) for path in sorted(args.cache_dir.iterdir()) if path.is_file()},
        "elapsed_seconds": time.perf_counter() - start,
        "unicode_scope": "valid Unicode strings encodable as strict UTF-8; no normalization; lone surrogate code points excluded",
        "special_token_policy": "encode_ordinary treats literal <|endoftext|> as ordinary text; EOT insertion is a separate caller operation",
        "corpus_records": corpus_records, "unicode_records": unicode_records})
    write_json(args.output, metrics)
    print(json.dumps({key: metrics[key] for key in ("run_id", "all_passed", "corpus_documents_checked",
        "corpus_documents_passed", "unicode_cases_checked", "unicode_cases_passed", "encode_mismatches",
        "roundtrip_failures", "exceptions", "corpus_raw_utf8_bytes", "corpus_reference_tokens")}, indent=2))
    print(f"Scope: first {len(corpus_records)} of {total_documents} actual JSONL documents; documents were not split into paragraphs.")
    print(f"Evidence: {args.output}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
