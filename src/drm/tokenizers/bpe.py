"""Byte BPE with weighted pair indexing; reference GPT-2 mode uses public ranks."""
from collections import Counter, defaultdict
import base64
import heapq
import json
from pathlib import Path
import regex

GPT2_PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"


def merge_pair(ids, pair, new_id):
    output, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            output.append(new_id)
            i += 2
        else:
            output.append(ids[i])
            i += 1
    return tuple(output)


class BPETokenizer:
    def __init__(self, vocab=None, merges=None, pattern=GPT2_PATTERN, eot_id=None, name='custom'):
        self.vocab = dict(vocab or {i: bytes([i]) for i in range(256)})
        self.merges = list(merges or [])
        self.pattern = pattern
        self._regex = regex.compile(pattern)
        self.name = name
        self.eot_id = max(self.vocab) + 1 if eot_id is None else int(eot_id)
        self.vocab_size = max(max(self.vocab), self.eot_id) + 1
        self.ranks = {data: i for i, data in self.vocab.items()}

    def _encode_piece(self, data):
        if data in self.ranks:
            return [self.ranks[data]]
        pieces = [bytes([b]) for b in data]
        while len(pieces) > 1:
            candidates = [(self.ranks.get(pieces[i] + pieces[i + 1], float('inf')), i)
                          for i in range(len(pieces) - 1)]
            rank, position = min(candidates)
            if rank == float('inf'):
                break
            pieces[position:position + 2] = [pieces[position] + pieces[position + 1]]
        return [self.ranks[p] for p in pieces]

    def encode(self, text):
        return [token for piece in self._regex.findall(text)
                for token in self._encode_piece(piece.encode('utf-8'))]

    def decode(self, ids):
        return b''.join(self.vocab[int(i)] for i in ids if int(i) != self.eot_id).decode('utf-8')

    @classmethod
    def from_gpt2(cls):
        """Import vocabulary/ranks only; encoding is performed by this implementation."""
        import tiktoken
        reference = tiktoken.get_encoding('gpt2')
        vocab = {rank: data for data, rank in reference._mergeable_ranks.items()}
        return cls(vocab, pattern=reference._pat_str, eot_id=reference.eot_token, name='gpt2')

    def save(self, path):
        data = {'type': 'byte-bpe', 'name': self.name, 'pattern': self.pattern,
                'eot_id': self.eot_id, 'merges': self.merges,
                'vocab': {str(i): base64.b64encode(b).decode('ascii') for i, b in self.vocab.items()}}
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls({int(i): base64.b64decode(b) for i, b in data['vocab'].items()},
                   data['merges'], data['pattern'], data['eot_id'], data['name'])


class BPETrainer:
    """Heap-indexed weighted-word trainer; only affected words are rescanned per merge."""
    def __init__(self, vocab_size=8192, min_frequency=2, pattern=GPT2_PATTERN):
        if vocab_size < 257:
            raise ValueError('vocab_size includes 256 bytes and EOT and must be >=257')
        self.vocab_size, self.min_frequency, self.pattern = vocab_size, min_frequency, pattern

    def train(self, texts):
        counts = Counter(piece.encode('utf-8') for text in texts
                         for piece in regex.findall(self.pattern, text))
        words = [tuple(word) for word in counts]
        weights = list(counts.values())
        pair_counts = Counter()
        index = defaultdict(set)
        def alter(word_id, sign):
            local = Counter(zip(words[word_id], words[word_id][1:]))
            for pair, count in local.items():
                pair_counts[pair] += sign * count * weights[word_id]
                if sign > 0:
                    index[pair].add(word_id)
                else:
                    index[pair].discard(word_id)
            return local
        for i in range(len(words)):
            alter(i, 1)
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)
        vocab = {i: bytes([i]) for i in range(256)}
        merges = []
        while len(vocab) + 1 < self.vocab_size and heap:
            negative, pair = heapq.heappop(heap)
            if -negative != pair_counts[pair]:
                continue
            if -negative < self.min_frequency:
                break
            new_id = len(vocab)
            vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
            merges.append([pair[0], pair[1], new_id])
            affected = list(index[pair])
            changed = set()
            for word_id in affected:
                changed.update(alter(word_id, -1))
                words[word_id] = merge_pair(words[word_id], pair, new_id)
                changed.update(alter(word_id, 1))
            for updated in changed:
                if pair_counts[updated] > 0:
                    heapq.heappush(heap, (-pair_counts[updated], updated))
        return BPETokenizer(vocab, merges, self.pattern)

