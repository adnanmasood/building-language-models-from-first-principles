# Part 8 experiment decisions

2026-11-27. The approved article study ends at update 3,815 (500,039,680
scored targets). The cosine horizon remains 19,109 updates (2,504,654,848
targets); all checkpoints retain that schedule and a non-repeating data cursor.

Unspecified AdamW settings are beta1=0.9, beta2=0.999, epsilon=1e-8.
Dropout is zero. Learned positions are local to each 2,048-token sequence.
Every complete document contributes its ordinary GPT-2 tokens and one scored
terminal EOT. That EOT starts the next document's input attention segment.
Sequence row boundaries also isolate attention. Exact effective updates always
contain 64 sequences and 131,072 targets.

The source stream uses pinned FineWeb-Edu sample-10BT parquet paths in sorted
order and physical row order. The first eligible complete-document prefix
covering the full horizon is retained. Rejected, duplicate and unretained rows
are counted separately. Exact UTF-8 SHA256 deduplication includes earlier source
rows whether accepted or rejected. Exact and any 13-word evaluation overlap
are excluded. The inherited Unicode/casefold/word-hash method cannot establish
absence of paraphrases, translations, short overlap or semantic contamination.

HellaSwag uses all 10,042 pinned validation cases, zero shots, identical GPT-2
tokenizer, FP32 model forward and FP64 loss, and a common 1,024-token limit.
All four choices receive the same retained prompt suffix, chosen from the longest
choice without consulting the answer. No EOT is added to nonempty prompts and
no terminal EOT is scored. Normalized accuracy divides continuation log
likelihood by cleaned ending character count, excluding the separator space.
Preprocessing follows EleutherAI lm-evaluation-harness HellaSwag utils.py:
strip, replace the title marker, remove brackets, then one double-space pass.
This context-allocation rule is explicitly recorded; scores are not asserted
to be interchangeable with unrelated harness runs.

The published-weight CPU fidelity check initially exceeded its unchanged FP32
absolute 1e-4 tolerance (maximum 1.373291015625e-4). Part 8's isolated
transformer copy now uses GPT-2's explicit GELU-new expression and operation
order rather than PyTorch's fused tanh approximation. All 32 relevant inherited
and Part 8 contract/training tests then passed, including published weights,
cache precision, tokenizer identity and resume tests. Part 7 files are unchanged.

Optimization uses three disjoint timing windows after two warmup updates per
case, fixed initial seed and data, and a common eight-update budget. Controls
change one option at a time. Warmup includes compilation and remains reported
separately from sustained timing. MLP bound methods are compiled to preserve
canonical uncompiled state keys and keep variable document layouts outside
stable numerical graphs. The full-shape resume gate uses declared model
atol=1e-6/rtol=1e-5, optimizer atol=1e-8/rtol=1e-4, exact RNG, schedule and
cursor equality. FlashAttention backward is not claimed bitwise deterministic.

Rolling checkpoints occur every 50 updates; the last two plus milestones at
763, 2,289 and 3,815 updates are retained. Their target counts are approximately
100M, 300M and 500M. The first 32 frozen FineWeb documents provide bounded
monitoring every 500 updates, without selecting a checkpoint or changing the
predeclared training schedule. Final evaluation uses both complete heldouts.

Power telemetry, when available, is sparse nvidia-smi device power. It is not
wall power and is not integrated into an unsupported energy estimate.
