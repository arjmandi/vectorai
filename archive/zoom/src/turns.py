"""A user can request a longer view without revealing any earlier generated answer."""

OPEN = "<|im_start|>user\n"
CLOSE = "<|im_end|>\n<|im_start|>assistant\n"
INSTRUCTION = (
    "Use only the supplied passages. The bracketed numbers give their original order in the book. "
    "Passages can appear in another order here. If the evidence is insufficient, write Unknown. "
    "Give the shortest answer that covers every part of the question. Preserve necessary details. "
    "Return the answer alone, with no citations, analysis or commentary.\n\n"
)
MEMORY = (
    "Answer this literature question from memory. If you do not know, write Unknown. "
    "Give the shortest answer that covers every part of the question. Preserve necessary details. "
    "Return the answer alone, with no citations, analysis or commentary.\n\n"
)
COSTS = (256, 512, 1024, 1536)
SINGLE = ("free", "large", "fixed96", "cap4")


def passage(i, text):
    return f"[{i + 1}] {text.strip()}\n\n"


def prompt(q, blocks, memory=False):
    if (memory and blocks) or not q.strip():
        raise ValueError("Check question and source")
    return (MEMORY if memory else INSTRUCTION) + "".join(blocks) + "Question. " + q.strip()


def formatted(user):
    if "<|im_" in user:
        raise ValueError("Chat marker inside source")
    return OPEN + user + CLOSE


def sequence(names, cuts):
    z = 0
    result = []
    for group in cuts:
        current = names[z : z + len(group)]
        if len(current) != len(group) or set(current) != set(group):
            raise ValueError("Changed a release")
        z += len(group)
        result.append(tuple(names[:z]))
    if len(names) != z:
        raise ValueError("Spare paragraphs")
    return result


def unfold(ids, shown):
    rows = []
    for positions, masks in zip(ids, shown, strict=True):
        levels = []
        before = frozenset()
        for m in masks:
            current = frozenset(map(int, positions[m]))
            if len(current) != m.sum() or before - current:
                raise ValueError("Invalid source addresses or release")
            levels.append(current - before)
            before = current
        rows.append(tuple(levels))
    return rows
