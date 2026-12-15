"""Source-preserving candidate boundaries, shared by training and the local tool."""

import re

W = re.compile(r"[a-z0-9]+")


def sentences(body):
    matches = []
    for m in re.finditer(r'(?s).+?(?:[.!?](?=\s+["“(\[A-Z0-9])|$)', body):
        txt = m.group().strip()
        n = len(txt.split())
        if not 5 <= n <= 65:
            continue
        chars = sum(c.isalpha() for c in txt)
        if chars < 0.56 * len(txt) or len(W.findall(txt.lower())) < 5:
            continue
        if not txt.endswith((".", "?", "!")):
            continue
        start = m.start() + len(m.group()) - len(m.group().lstrip())
        assert body[start : start + len(txt)] == txt
        matches.append((txt, start))
    return matches
