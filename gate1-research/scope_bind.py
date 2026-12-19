"""Answer a literal adjacency query on recovered public directions. No source-specific rules."""

import re

import numpy as np

PATTERN = re.compile(r'Which word immediately precedes "([A-Za-z]+ [A-Za-z]+)"[?]')


def prompt(auxiliary, operator):
    return f'Which word immediately precedes "{auxiliary} {operator}"?'


def one(tok, ids, question):
    query = PATTERN.fullmatch(question)
    if query is None:
        raise ValueError("Expected an adjacency question")
    text = " " + query[1] + " "
    body = tok.decode(ids.tolist(), skip_special_tokens=False)
    end = body.find(text)
    if end < 0 or end != body.rfind(text):
        return -1, -1
    start = body.rfind(" ", 0, end)
    if start < 0 or re.fullmatch(r" [A-Za-z]+", body[start:end]) is None:
        return -1, -1
    # Match the generated span back to its own decoded positions, even if other pieces
    # do not retokenize canonically. Never consult a source offset.
    label = tok.encode(body[start:end], add_special_tokens=False).ids
    for i in np.flatnonzero(ids == label[0]):
        j = int(i) + len(label)
        if (
            ids[i:j].tolist() == label
            and len(tok.decode(ids[:i].tolist(), skip_special_tokens=False)) == start
        ):
            return int(i), j
    return -1, -1


def answers(tok, ids, questions):
    return np.array([one(tok, ids, q) for q in questions], dtype="i8").reshape(-1, 2)
