"""Verified reference to the public GPT-2 vocabulary used in Parts 8–10."""

import hashlib
import json
from pathlib import Path


class TiktokenGPT2:
    """Use the original ordinary encoder and check the training-time vocabulary."""

    def __init__(self, identity):
        import tiktoken

        self.identity = dict(identity)
        self.encoding = tiktoken.get_encoding("gpt2")
        self.eot_id = self.encoding.eot_token
        self.vocab_size = self.encoding.n_vocab
        ranks = self.encoding._mergeable_ranks
        digest = hashlib.sha256()
        for token, rank in sorted(ranks.items(), key=lambda pair: pair[1]):
            digest.update(len(token).to_bytes(4, "little") + token + rank.to_bytes(4, "little"))
        expected = {
            "name": "published tiktoken gpt2",
            "vocab_size": self.vocab_size,
            "eot_id": self.eot_id,
            "ordinary_encoding": True,
            "pattern": self.encoding._pat_str,
            "mergeable_ranks_sha256": digest.hexdigest(),
        }
        if {key: self.identity.get(key) for key in expected} != expected:
            raise ValueError("installed GPT-2 vocabulary differs from the training tokenizer identity")
        self.pattern = self.encoding._pat_str
        self.vocab = {rank: token for token, rank in ranks.items()}

    def encode(self, text):
        return self.encoding.encode_ordinary(text)

    def decode(self, ids):
        return self.encoding.decode([int(token) for token in ids if int(token) != self.eot_id], errors="strict")

    def save(self, path):
        Path(path).write_text(
            json.dumps({"type": "tiktoken-gpt2", "identity": self.identity}, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "tiktoken-gpt2":
            raise ValueError("expected a public GPT-2 tokenizer reference")
        return cls(payload["identity"])
