"""Two distinct question interfaces. Only prompt text crosses into the reader."""

import re

import numpy as np

REF = re.compile(r"#([0-9]+)")
PUBLIC = {
    "member of": "What is {s} a member of?",
    "country": "What country is {s} in?",
    "place of birth": "Where was {s} born?",
    "place of death": "Where did {s} die?",
    "performer": "Who performs {s}?",
    "spouse": "Who is the spouse of {s}?",
    "headquarters location": "Where is {s} headquartered?",
    "located in the administrative territorial entity": "Where is {s} located?",
    "shares border with": "What borders {s}?",
}


def expand(template, answers):
    def previous(match):
        j = int(match[1]) - 1
        if not 0 <= j < len(answers):
            raise ValueError("Reference must point backwards")
        return answers[j]

    q = REF.sub(previous, template)
    if ">>" not in template:
        return q
    a, b = q.split(">>", 1)
    return PUBLIC.get(b.strip(), "What is the {r} of {s}?").format(s=a.strip(), r=b.strip())


def respond(tok, ids, prompts, query):
    """First the unchanged question. The optional second track only uses its own answers."""
    if len(prompts) < 1 or len(prompts) > 5 or not all(isinstance(s, str) for s in prompts):
        raise ValueError("Invalid public question")
    coords = []
    prev = []
    for j, s in enumerate(prompts):
        q = expand(s, prev) if j else s
        a, b = map(int, query(tok, ids, [q])[0])
        if not 0 <= a < b <= len(ids):
            if (a, b) != (-1, -1):
                raise ValueError("Wrong span")
            label = ""
        else:
            label = tok.decode(ids[a:b].tolist(), skip_special_tokens=False).strip()
        if j:
            prev.append(label)
        coords.append((a, b))
    return np.array(coords, dtype="i8")
