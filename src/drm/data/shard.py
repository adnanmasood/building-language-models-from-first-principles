"""Streaming uint16 shards with provenance and a resumable token cursor.

Files are memory mapped on the host. This does not imply zero-copy device input;
the training loop explicitly transfers each int64 batch to its compute device.
"""
import bisect
import hashlib
import json
import os
from pathlib import Path
from collections.abc import Iterable, Sequence
import numpy as np
import torch


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_shards(documents: Iterable[Sequence[int]], directory: str | Path, *,
                 vocab_size: int, eot_id: int = 0, shard_tokens: int = 1_000_000,
                 document_hashes: Iterable[str] | None = None, source: dict | None = None,
                 split: str = "train", tokenizer_sha256: str | None = None) -> Path:
    """Stream tokenized documents to shards; never co-mingle split directories.

    Supply SHA-256 hashes of raw UTF-8 documents when available. Without them,
    hashes are of uint32 token IDs and explicitly labeled as such; do not compare
    hash sets from different hash domains.
    """
    if not 1 <= vocab_size <= 65536 or not 0 <= eot_id < vocab_size or shard_tokens < 2:
        raise ValueError("uint16 vocabulary, valid EOT, and shard_tokens >=2 required")
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    if tokenizer_sha256 is not None and (len(tokenizer_sha256) != 64 or any(c not in '0123456789abcdef' for c in tokenizer_sha256)):
        raise ValueError("tokenizer_sha256 must be a lowercase SHA-256 digest")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists() or list(directory.glob("shard-*.bin")):
        raise FileExistsError("refusing to overwrite an existing shard dataset")
    hashes = iter(document_hashes) if document_hashes is not None else None
    shards, entries, buffer, used, offset = [], [], np.empty(shard_tokens, dtype="<u2"), 0, 0

    def flush():
        nonlocal used
        if not used:
            return
        name = f"shard-{len(shards):05d}.bin"
        temporary = directory / (name + ".tmp")
        with temporary.open("wb") as output:
            output.write(buffer[:used].tobytes())
            output.flush()
            os.fsync(output.fileno())
        path = directory / name
        os.replace(temporary, path)
        shards.append({"file": name, "tokens": used, "bytes": 2 * used, "sha256": file_sha256(path)})
        used = 0

    def append(values):
        nonlocal used, offset
        position = 0
        while position < len(values):
            take = min(shard_tokens - used, len(values) - position)
            buffer[used:used+take] = values[position:position+take]
            used += take
            position += take
            offset += take
            if used == shard_tokens:
                flush()

    append([eot_id])
    for document in documents:
        raw = np.asarray(document)
        if raw.ndim != 1 or (raw.size and not np.issubdtype(raw.dtype, np.integer)):
            raise ValueError("token IDs must be a one-dimensional integer sequence")
        if (raw < 0).any() or (raw >= vocab_size).any() or (raw == eot_id).any():
            raise ValueError("ordinary tokens must fit the vocabulary and exclude EOT")
        if hashes is not None:
            try: digest = next(hashes)
            except StopIteration as exc: raise ValueError("too few document hashes") from exc
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("expected lowercase SHA-256 document hashes")
        else:
            digest = hashlib.sha256(raw.astype("<u4").tobytes()).hexdigest()
        entries.append({"sha256": digest, "start": offset, "tokens": int(raw.size)})
        append(raw)
        append([eot_id])
    if not entries:
        raise ValueError("at least one document is required")
    if hashes is not None and next(hashes, None) is not None:
        raise ValueError("too many document hashes")
    flush()
    manifest = {"schema_version": 1, "dtype": "uint16", "byte_order": "little",
                "split": split, "vocab_size": vocab_size, "eot_id": eot_id,
                "tokens": offset, "packing": "initial EOT; ordinary document tokens; terminal EOT shared as next start",
                "document_hash_kind": "raw_utf8" if hashes is not None else "token_ids_uint32_le",
                "source": source or {}, "tokenizer_sha256": tokenizer_sha256,
                "shards": shards, "documents": entries}
    path = directory / "manifest.json"
    temporary = directory / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return path


def verify_no_overlap(train_manifest: str | Path, validation_manifest: str | Path) -> bool:
    train = json.loads(Path(train_manifest).read_text())
    validation = json.loads(Path(validation_manifest).read_text())
    if train["document_hash_kind"] != validation["document_hash_kind"]:
        raise ValueError("cannot compare document hashes from different hash domains")
    overlap = {row["sha256"] for row in train["documents"]} & {row["sha256"] for row in validation["documents"]}
    if overlap:
        raise ValueError(f"{len(overlap)} exact documents overlap train and validation")
    return True


class ShardDataset:
    """Sequential batches with exact restart state and bounded host allocation."""
    def __init__(self, manifest: str | Path, *, verify: bool = True):
        self.path = Path(manifest)
        self.manifest = json.loads(self.path.read_text())
        self.fingerprint = file_sha256(self.path)
        if self.manifest.get("dtype") != "uint16" or self.manifest.get("byte_order") != "little":
            raise ValueError("only little-endian uint16 manifests are supported")
        self.eot_id, self.vocab_size = self.manifest["eot_id"], self.manifest["vocab_size"]
        self.arrays, self.offsets = [], [0]
        for shard in self.manifest["shards"]:
            path = self.path.parent / shard["file"]
            if path.stat().st_size != shard["tokens"] * 2:
                raise ValueError(f"incorrect shard size: {path.name}")
            if verify and file_sha256(path) != shard["sha256"]:
                raise ValueError(f"checksum mismatch: {path.name}")
            self.arrays.append(np.memmap(path, dtype="<u2", mode="r"))
            self.offsets.append(self.offsets[-1] + shard["tokens"])
        self.total_tokens = self.offsets[-1]
        if self.total_tokens != self.manifest["tokens"] or self.total_tokens < 2:
            raise ValueError("invalid total token count")
        # The terminal EOT and the initial EOT represent the same boundary on
        # epoch wrap. Excluding the duplicate prevents an artificial empty doc.
        self.stream_tokens = self.total_tokens - 1
        self.cursor, self.epochs = 0, 0

    def _read(self, start: int, length: int) -> np.ndarray:
        result = np.empty(length, dtype=np.int64)
        written = 0
        while written < length:
            position = (start + written) % self.stream_tokens
            index = bisect.bisect_right(self.offsets, position) - 1
            take = min(length - written, self.offsets[index + 1] - position, self.stream_tokens - position)
            result[written:written+take] = self.arrays[index][position-self.offsets[index]:position-self.offsets[index]+take]
            written += take
        return result

    def next_batch(self, batch_size: int, context_length: int):
        if batch_size < 1 or context_length < 1:
            raise ValueError("positive batch and context required")
        rows = []
        for _ in range(batch_size):
            rows.append(self._read(self.cursor, context_length + 1))
            advanced = self.cursor + context_length
            self.epochs += advanced // self.stream_tokens
            self.cursor = advanced % self.stream_tokens
        values = torch.from_numpy(np.stack(rows))
        return values[:, :-1], values[:, 1:]

    def state_dict(self):
        return {"manifest_sha256": self.fingerprint, "cursor": self.cursor, "epochs": self.epochs}

    def load_state_dict(self, state):
        if state["manifest_sha256"] != self.fingerprint:
            raise ValueError("checkpoint belongs to a different shard manifest")
        if not 0 <= state["cursor"] < self.stream_tokens or state["epochs"] < 0:
            raise ValueError("invalid data cursor")
        self.cursor, self.epochs = state["cursor"], state["epochs"]
