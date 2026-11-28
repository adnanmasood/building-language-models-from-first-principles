"""A delimiter diagnostic, not a grammar or semantic-coherence benchmark."""
from collections import Counter


def closing_rate(text: str, max_span: int = 200) -> dict:
    if max_span < 1:
        raise ValueError("max_span must be positive")
    brackets = {"(": ")", "[": "]", "{": "}"}
    closing = set(brackets.values())
    quote_pairs = {'"': '"', '“': '”'}
    stack, quote = [], None
    opened, closed_on_time, closed_late = Counter(), Counter(), Counter()
    unmatched, escaped, previous_backslashes = 0, False, 0
    for position, char in enumerate(text):
        escaped = previous_backslashes % 2 == 1
        previous_backslashes = previous_backslashes + 1 if char == "\\" else 0
        if escaped:
            continue
        if quote is not None:
            kind, start = quote
            if char == quote_pairs[kind]:
                (closed_on_time if position - start <= max_span else closed_late)[kind] += 1
                quote = None
            continue
        if char in quote_pairs:
            quote = (char, position); opened[char] += 1
        elif char == '”':
            unmatched += 1
        elif char in brackets:
            stack.append((char, position)); opened[char] += 1
        elif char in closing:
            if stack and brackets[stack[-1][0]] == char:
                kind, start = stack.pop()
                (closed_on_time if position - start <= max_span else closed_late)[kind] += 1
            else:
                unmatched += 1
    total = sum(opened.values())
    return {"max_span_unicode_characters": max_span, "opened": total,
            "closed_within_span": sum(closed_on_time.values()), "closed_late": sum(closed_late.values()),
            "unclosed": len(stack) + int(quote is not None), "unmatched_closers": unmatched,
            "closing_rate": sum(closed_on_time.values()) / total if total else None,
            "by_delimiter": {kind: {"opened": count, "closed_within_span": closed_on_time[kind],
                                     "closed_late": closed_late[kind]} for kind, count in opened.items()},
            "protocol": "nested (),[],{}; straight/curly double quotes; escaped delimiters ignored; brackets inside quotes ignored; apostrophes excluded"}


def evaluate_closing_rate(samples: list[str], max_span: int = 200) -> dict:
    records = [closing_rate(text, max_span) for text in samples]
    opened = sum(x["opened"] for x in records)
    closed = sum(x["closed_within_span"] for x in records)
    return {"samples": len(records), "opened": opened, "closed_within_span": closed,
            "closing_rate": closed / opened if opened else None, "records": records}
