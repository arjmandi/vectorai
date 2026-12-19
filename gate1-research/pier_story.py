"""Original fixture for a qualitative demonstration, kept out of the reader bundle."""

import hashlib
from pathlib import Path

import numpy as np
from qa_data import Source, target_span

HERE = Path(__file__).parent
EDITS = (
    ("Nora handed the brass key to Omar", "Omar handed the brass key to Nora"),
    (
        "opened the east gate. She did not open the west gate",
        "opened the west gate. She did not open the east gate",
    ),
    ("nine chairs", "eleven chairs"),
    ("Stone Wharf", "Pine Wharf"),
)
# The grader locates the intended occurrence within the relevant paragraph.
REQUESTS = (
    ("Who handed over the brass key?", 2, "Nora", "Omar"),
    ("Who received the brass key?", 2, "Omar", "Nora"),
    ("Which gate did the inspector open?", 4, "east gate", "west gate"),
    ("Which gate did the inspector not open?", 4, "west gate", "east gate"),
    ("How many chairs were in the reading room?", 6, "nine", "eleven"),
    ("Which boat carried the atlas?", 3, "Finch", "Finch"),
    ("Where did the boat carrying the atlas dock?", 8, "Stone Wharf", "Pine Wharf"),
    ("Who was the first reader to borrow a book?", 9, "Alice", "Alice"),
)


def document(tok, changed):
    s = (HERE / "pier.txt").read_text().strip()
    if changed:
        for a, b in EDITS:
            assert s.count(a) == 1
            s = s.replace(a, b)
    enc = tok.encode(s, add_special_tokens=False)
    ids = np.asarray(enc.ids, dtype="<u2")
    records = []
    for j, (q, k, before, after) in enumerate(REQUESTS):
        target = after if changed else before
        block = s.split("\n\n")[k]
        assert block.count(target) == 1
        left = s.index(block) + block.index(target)
        coord = target_span(np.asarray(enc.offsets).T, left, left + len(target) - 1)
        records.append(dict(qid=str(j), question=q, answers=[target], spans=[coord]))
    return Source(s, ids, records, hashlib.sha256(ids.tobytes()).hexdigest())


if __name__ == "__main__":
    from qa_data import checked_model

    tok = checked_model()
    for changed in (False, True):
        d = document(tok, changed)
        print(d.uid, len(d.ids), len(d.text.encode()), len(d.question_rows))
