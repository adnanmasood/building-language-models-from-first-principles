import hashlib
import json
import numpy as np
import pytest
import torch
from drm.data.pack import pack_documents, document_attention_mask
from drm.data.shard import write_shards, ShardDataset, verify_no_overlap
from drm.data.memory_task import memory_gap

pytestmark = pytest.mark.unit


def test_packing_and_block_diagonal_attention():
    values = pack_documents([[1, 2], [3, 4]])
    np.testing.assert_array_equal(values, [0, 1, 2, 0, 3, 4, 0])
    mask = document_attention_mask(torch.from_numpy(values).unsqueeze(0))[0, 0]
    assert mask[2, 0] and mask[2, 1]
    assert not mask[4, 1] and not mask[1, 2]
    assert mask[4, 3] and mask.diag().all()


def test_shards_cross_files_and_epoch_wrap_without_double_boundary(tmp_path):
    path = write_shards([[1, 2], [3, 4]], tmp_path, vocab_size=6, shard_tokens=3)
    manifest = json.loads(path.read_text())
    assert [row["tokens"] for row in manifest["shards"]] == [3, 3, 1]
    assert manifest["document_hash_kind"] == "token_ids_uint32_le"
    data = ShardDataset(path)
    x, y = data.next_batch(1, 8)
    assert x.tolist() == [[0, 1, 2, 0, 3, 4, 0, 1]]
    assert y.tolist() == [[1, 2, 0, 3, 4, 0, 1, 2]]
    assert data.state_dict()["cursor"] == 2
    clone = ShardDataset(path)
    clone.load_state_dict(data.state_dict())
    for a, b in zip(data.next_batch(2, 5), clone.next_batch(2, 5)):
        assert torch.equal(a, b)


def test_uint16_bounds_and_overwrite_protection(tmp_path):
    with pytest.raises(ValueError): write_shards([[65536]], tmp_path / "bad", vocab_size=65536)
    with pytest.raises(ValueError): write_shards([[1.1]], tmp_path / "float", vocab_size=4)
    path = write_shards([[65535]], tmp_path / "good", vocab_size=65536)
    assert ShardDataset(path).next_batch(1, 1)[1].item() == 65535
    with pytest.raises(FileExistsError): write_shards([[1]], path.parent, vocab_size=4)


def test_checksum_failure_and_cross_dataset_cursor_rejection(tmp_path):
    first = write_shards([[1, 2]], tmp_path / "a", vocab_size=4)
    second = write_shards([[2, 1]], tmp_path / "b", vocab_size=4)
    with pytest.raises(ValueError, match="different shard"):
        ShardDataset(second).load_state_dict(ShardDataset(first).state_dict())
    shard = first.parent / "shard-00000.bin"
    content = bytearray(shard.read_bytes())
    content[2] = 3
    shard.write_bytes(content)
    with pytest.raises(ValueError, match="checksum"):
        ShardDataset(first)


def test_document_hash_overlap_and_domains(tmp_path):
    a = write_shards([[1, 2]], tmp_path / "a", vocab_size=4)
    b = write_shards([[1, 2]], tmp_path / "b", vocab_size=4, split="validation")
    c = write_shards([[2, 1]], tmp_path / "c", vocab_size=4, split="validation")
    with pytest.raises(ValueError, match="overlap"): verify_no_overlap(a, b)
    assert verify_no_overlap(a, c)
    d = write_shards([[2, 1]], tmp_path / "d", vocab_size=4,
                     document_hashes=[hashlib.sha256(b"raw text").hexdigest()])
    with pytest.raises(ValueError, match="hash domains"): verify_no_overlap(a, d)


def test_memory_task_is_seeded_and_supervises_recall_only():
    x, y = memory_gap(batch_size=5, gap=7, vocab_size=12, seed=10)
    a, b = memory_gap(batch_size=5, gap=7, vocab_size=12, seed=10)
    assert torch.equal(x, a) and torch.equal(y, b)
    assert torch.equal(y[:, -1], x[:, 0])
    assert (y[:, :-1] == -100).all() and (x[:, -1] == 1).all()
    assert not (x[:, 1:-1] == x[:, :1]).any()
