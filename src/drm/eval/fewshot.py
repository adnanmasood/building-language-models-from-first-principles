"""Deterministic few-shot generation evaluation with disjoint demonstrations."""
from dataclasses import asdict, dataclass
import random
from drm.models.base import Sampler
from drm.infer import decode_completion


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    answer: str


def arithmetic_examples(count: int, *, seed: int = 42, prefix: str = "arithmetic") -> list[Example]:
    if not 0 <= count <= 8100:
        raise ValueError("two-digit addition supports 0..8100 unique ordered pairs")
    pairs = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    selected = random.Random(seed).sample(pairs, count)
    return [Example(f"{prefix}-{a}-{b}", f"{a} + {b}", str(a + b)) for a, b in selected]


def format_prompt(query: Example, demonstrations: list[Example], *, instruction: str = "Complete each answer.") -> str:
    if any(example.id == query.id or example.question == query.question for example in demonstrations):
        raise ValueError("query overlaps its demonstration set")
    if len({x.question for x in demonstrations}) != len(demonstrations):
        raise ValueError("duplicate demonstrations")
    completed = [f"Question: {x.question}\nAnswer: {x.answer}" for x in demonstrations]
    return "\n\n".join([instruction, *completed, f"Question: {query.question}\nAnswer:"])


def evaluate_fewshot(model, tokenizer, examples: list[Example], demonstrations: list[Example], *,
                     shots=(0, 1, 5), max_new_tokens: int = 16,
                     instruction: str = "Complete each answer.") -> dict:
    """Exact match on the first nonempty generated line, stripped of whitespace.

    This is a generation protocol, not a benchmark-equivalent likelihood score.
    Questions and IDs must be disjoint; overlong prompts fail rather than silently
    dropping the in-context examples being compared.
    """
    if not examples or max_new_tokens < 1 or not shots or min(shots) < 0:
        raise ValueError("provide examples, nonnegative shot counts, and a positive generation budget")
    if max(shots) > len(demonstrations):
        raise ValueError("not enough demonstrations for the requested shot counts")
    if len({x.id for x in examples}) != len(examples):
        raise ValueError("evaluation IDs must be unique")
    query_questions = {x.question for x in examples}
    if query_questions & {x.question for x in demonstrations}:
        raise ValueError("evaluation and demonstration questions must be disjoint")
    results = []
    for shot_count in shots:
        records = []
        for query in examples:
            prompt = format_prompt(query, demonstrations[:shot_count], instruction=instruction)
            ids = [tokenizer.eot_id] + tokenizer.encode(prompt)
            limit = getattr(model, "context_length", None)
            if limit is not None and len(ids) + max_new_tokens > limit:
                raise ValueError(f"prompt {query.id} with {shot_count} shots exceeds context budget")
            generated = model.generate(ids, max_new_tokens, Sampler(temperature=0))
            continuation = decode_completion(tokenizer, generated[len(ids):])
            lines = [line.strip() for line in continuation.splitlines() if line.strip()]
            answer = lines[0] if lines else ""
            records.append({**asdict(query), "prediction": answer, "continuation": continuation,
                            "correct": answer == query.answer.strip(), "prompt_tokens": len(ids)})
        results.append({"shots": shot_count, "accuracy": sum(x["correct"] for x in records) / len(records),
                        "records": records})
    return {"protocol": "greedy generation; stop at EOT; first nonempty line; case-sensitive exact match",
            "max_new_tokens": max_new_tokens, "results": results}
