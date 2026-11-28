"""A transparent character tokenizer with an explicit optional byte fallback."""
import json
from pathlib import Path


class CharTokenizer:
    eot_id = 0

    def __init__(self, characters, byte_fallback=False):
        self.characters = sorted(set(characters))
        if any(len(c) != 1 for c in self.characters):
            raise ValueError("characters must contain single Unicode code points")
        self.byte_fallback = bool(byte_fallback)
        self.offset = 257 if self.byte_fallback else 1
        self.char_to_id = {c: i + self.offset for i, c in enumerate(self.characters)}
        self.id_to_bytes = {i: c.encode('utf-8') for c, i in self.char_to_id.items()}
        if self.byte_fallback:
            self.id_to_bytes.update({i + 1: bytes([i]) for i in range(256)})
        self.vocab_size = self.offset + len(self.characters)

    @classmethod
    def from_texts(cls, texts, byte_fallback=False):
        return cls(set(''.join(texts)), byte_fallback=byte_fallback)

    def encode(self, text):
        result = []
        for char in text:
            if char in self.char_to_id:
                result.append(self.char_to_id[char])
            elif self.byte_fallback:
                result.extend(b + 1 for b in char.encode('utf-8'))
            else:
                raise ValueError(f"unseen character {char!r}; use a documented byte fallback or extend the training-derived vocabulary")
        return result

    def decode(self, ids):
        return b''.join(self.id_to_bytes[int(i)] for i in ids if int(i) != self.eot_id).decode('utf-8')

    def save(self, path):
        Path(path).write_text(json.dumps({'type': 'character', 'characters': self.characters,
                                        'byte_fallback': self.byte_fallback}, ensure_ascii=False, indent=2))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(data['characters'], data.get('byte_fallback', False))

