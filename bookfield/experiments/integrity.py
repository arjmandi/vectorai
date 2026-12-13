"""Recorded model judgments refer to one exact ordered set of questions and answers."""

import hashlib
import json

from .common import DATA, RESULTS


def signature(task):
    p = json.loads((DATA / f"{task}_prompts.json").read_text())
    a = json.loads((RESULTS / f"{task}_llm.json").read_text())
    pairs = [(q, ans["row"], ans["answer"]) for q, ans in zip(p, a, strict=True)]
    return hashlib.sha256(
        json.dumps(pairs, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def verify(task):
    reference = json.loads((DATA / "recordings.json").read_text())[task]
    if signature(task) != reference:
        raise ValueError(
            f"These {task} responses or inputs have changed. The recorded review applies only to the frozen recordings."
        )
