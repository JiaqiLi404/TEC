"""Build and score OVO-Bench questions."""

from __future__ import annotations

import re

BACKWARD, REALTIME, FORWARD = ("EPM", "ASI", "HLD"), ("OCR", "ACR", "ATR", "STU", "FPD", "OJR"), ("REC", "SSR", "CRR")
CATEGORIES = {"backward": BACKWARD, "realtime": REALTIME, "forward": FORWARD}
CATEGORY = {task: name for name, tasks in CATEGORIES.items() for task in tasks}

# Keep the released OVO-Bench prompt wording so answers use its scoring conventions.
BR_PROMPT_TEMPLATE = ("\nQuestion: {}\nOptions:\n{}\n\nRespond only with the letter corresponding to your chosen option "
                      "(e.g., A, B, C). \nDo not include any additional text or explanation in your response.\n")
REC_PROMPT_TEMPLATE = ("\nYou're watching a video in which people may perform a certain type of action repetively. \nThe "
                       "person performing this kind of action are referred to as 'they' in the following statement.\nYou're "
                       "task is to count how many times have different people in the video perform this kind of action in "
                       "total.\nOne complete motion counts as one. \nNow, answer the following question: {}\nProvide your "
                       "answer as a single number (e.g., 0, 1, 2, 3…) indicating the total count.\nDo not include any "
                       "additional text or explanation in your response.\n")
SSR_PROMPT_TEMPLATE = ("\nYou're watching a tutorial video which contain a sequential of steps. \nThe following is one step "
                       "from the whole procedures: \n{}\nYour task is to determine if the man or woman in the video is "
                       "currently performing this step.\nAnswer only with “Yes” or “No”.\nDo not include "
                       "any additional text or explanation in your response.\n")
CRR_PROMPT_TEMPLATE = ("\nYou're responsible of answering questions based on the video content. \nThe following question are "
                       "relevant to the latest frames, i.e. the end of the video.\n{}\nDecide whether existing visual content, "
                       "especially latest frames, i.e. frames that near the end of the video, provide enough information for "
                       "answering the question.\nAnswer only with “Yes” or “No”.\nDo not include any "
                       "additional text or explanation in your response.\n")


def prompt(task: str, query: str, options: list[str] | None = None) -> str:
    """Format the benchmark question for the model."""
    if task in BACKWARD or task in REALTIME:
        return BR_PROMPT_TEMPLATE.format(query, "; ".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(options)) + ";")
    template = {"REC": REC_PROMPT_TEMPLATE, "SSR": SSR_PROMPT_TEMPLATE, "CRR": CRR_PROMPT_TEMPLATE}.get(task)
    if template is None:
        raise KeyError(f"OVO-Bench has no task '{task}'")
    return template.format(query)


def final_line(text: str | None) -> str:
    """The answer STC scores: the last line of the stripped response ("" when there is none)."""
    lines = (text or "").strip().splitlines()
    return lines[-1] if lines else ""


def choice(response: str | None, n_options: int) -> int | None:
    """Return the index of the first standalone letter that names an available option."""
    for letter in re.findall(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", response or ""):
        if ord(letter) - 65 < int(n_options):
            return ord(letter) - 65
    return None


def score(task: str, response: str | None, answer, n_options: int | None = None) -> int:
    """Score the answer against the benchmark target."""
    if task in BACKWARD or task in REALTIME:
        return int(choice(response, n_options) == int(answer))
    return official_score(task, response, answer)


def official_score(task: str, response: str | None, answer) -> int:
    """Apply the benchmark's reference scoring rule."""
    if response is None:
        return 0
    if task in BACKWARD or task in REALTIME:
        return int(chr(65 + int(answer)) in response)
    if task == "REC":
        return int("".join(re.findall(r"\d+", response)) == str(answer))
    if task in ("SSR", "CRR"):
        if (response == "N" and int(answer) == 0) or (response == "Y" and int(answer) == 1):
            return 1
        return int(("No" if int(answer) == 0 else "Yes") in response)
    raise KeyError(f"OVO-Bench has no task '{task}'")


def weights(tasks: list[str]) -> list[float]:
    """Weight each task according to the benchmark aggregation."""
    count: dict[str, int] = {}
    for task in tasks:
        count[task] = count.get(task, 0) + 1
    present = {name: sum(1 for t in members if t in count) for name, members in CATEGORIES.items()}
    categories = sum(1 for n in present.values() if n)
    return [1.0 / (categories * present[CATEGORY[t]] * count[t]) for t in tasks]


def summary(scores: dict[str, list[float]]) -> dict[str, float]:
    """Aggregate sample scores by task and category."""
    out = {task: 100.0 * sum(v) / len(v) for task, v in scores.items() if v}
    means = {name: sum(out[t] for t in members if t in out) / sum(1 for t in members if t in out)
             for name, members in CATEGORIES.items() if any(t in out for t in members)}
    out.update({f"{name} avg": value for name, value in means.items()})
    out["overall"] = sum(means.values()) / len(means) if means else float("nan")
    return out
