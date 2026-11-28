import hashlib
import mmap
from pathlib import Path
import struct
import tempfile
text = "café"
utf8_bytes = list(text.encode("utf-8"))
assert len(text) == 4
assert utf8_bytes == [99, 97, 102, 195, 169]
print("code points:", len(text), "utf-8 bytes:", utf8_bytes)
token_ids = [50256, 42, 1000, 50256]
payload = struct.pack(f"<{len(token_ids)}H", *token_ids)
assert list(payload[:2]) == [80, 196]
assert list(payload[4:6]) == [232, 3]
with tempfile.TemporaryDirectory() as tmp:
    shard_path = Path(tmp) / "shard-00000.bin"
    shard_path.write_bytes(payload)
    digest = hashlib.sha256(shard_path.read_bytes()).hexdigest()
    with shard_path.open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
            restored = list(struct.unpack(f"<{len(view) // 2}H", view[:]))
assert restored == token_ids
print("payload bytes:", len(payload), "sha256 prefix:", digest[:12])
print("restored uint16 IDs:", restored)
