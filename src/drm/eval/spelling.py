"""Small character-counting diagnostic with exact, inspectable answers."""
import re
from drm.models.base import Sampler
from drm.infer import decode_completion


def character_count(word: str, character: str, *, case_sensitive: bool = True) -> int:
    if len(character) != 1:
        raise ValueError("character must be exactly one Unicode code point")
    return word.count(character) if case_sensitive else word.casefold().count(character.casefold())


def spelling_cases() -> list[dict]:
    return [{"word": word, "character": character, "expected": character_count(word, character)}
            for word, character in [("strawberry", "r"), ("banana", "a"), ("mississippi", "s"),
                                     ("bookkeeper", "o"), ("committee", "t"), ("attention", "t")]]


def evaluate_spelling(model, tokenizer, cases: list[dict] | None = None, *, max_new_tokens: int = 16) -> dict:
    cases = spelling_cases() if cases is None else cases
    if not cases or max_new_tokens < 1:
        raise ValueError("provide cases and a positive generation budget")
    records = []
    for case in cases:
        word, character = case["word"], case["character"]
        expected = character_count(word, character)
        prompt = f'How many times does the character "{character}" occur in "{word}"? Answer with one integer.\nAnswer:'
        ids = [tokenizer.eot_id] + tokenizer.encode(prompt)
        limit = getattr(model, "context_length", None)
        if limit is not None and len(ids) + max_new_tokens > limit:
            raise ValueError("spelling prompt and generation exceed context budget")
        generated = model.generate(ids, max_new_tokens, Sampler(temperature=0))
        output = decode_completion(tokenizer, generated[len(ids):])
        match = re.search(r"(?<![\w.\d+-])[+-]?\d+(?![\w.\d])", output)
        prediction = int(match.group()) if match else None
        records.append({"word": word, "character": character, "expected": expected,
                        "prediction": prediction, "output": output, "correct": prediction == expected})
    return {"protocol": "greedy; stop at EOT; case-sensitive Unicode code-point count; first standalone signed integer in continuation",
            "accuracy": sum(x["correct"] for x in records) / len(records), "records": records}
