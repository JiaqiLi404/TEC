"""Parse time intervals in grounding answers and score their overlap."""

from __future__ import annotations

import re

_SPAN = re.compile(  # Allow brackets around individual endpoints.
    r"\[?(\d+\.?\d*)\]?\s*(?:seconds?|secs?|sec|s)?\s*(?:to|and|-)\s*\[?(\d+\.?\d*)\]?\s*(?:seconds?|secs?|sec|s)?",
    flags=re.IGNORECASE,
)
_BRACKET = re.compile(  # Allow a comma-separated pair inside one set of brackets.
    r"\[\s*(\d+\.?\d*)\s*(?:seconds?|secs?|sec|s)?\s*,\s*(\d+\.?\d*)\s*(?:seconds?|secs?|sec|s)?\s*\]",
    flags=re.IGNORECASE,
)


def parse_span(text: str) -> tuple[float, float] | None:
    """Last ``a - b`` / ``a to b`` (each number possibly bracketed) / ``[a, b]`` pair in the answer (text inside <answer>
    tags is scanned last)."""
    texts = [text]
    tagged = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if tagged:
        texts.append(tagged.group(1))
    spans = []
    for chunk in texts:
        found = sorted((m.start(), m.group(1), m.group(2)) for pattern in (_SPAN, _BRACKET) for m in pattern.finditer(chunk))
        for _, a, b in found:
            try:
                spans.append((float(a), float(b)))
            except ValueError:
                pass
    return spans[-1] if spans else None


def temporal_iou(pred: tuple[float, float] | None, target: tuple[float, float]) -> float:
    """Score the temporal intersection over union, treating a missing interval as zero."""
    if pred is None:
        return 0.0
    inter = max(0.0, min(pred[1], target[1]) - max(pred[0], target[0]))
    union = max(0.0, max(pred[1], target[1]) - min(pred[0], target[0]))
    return inter / union if union > 0 else 0.0
