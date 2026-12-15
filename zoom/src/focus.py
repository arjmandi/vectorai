"""One fixed quotation, expandable to an exact local and global source interval."""

import re

BOUNDARY = re.compile(r"""(?<=[.!?…])["'”’)]*\s+|(?:\r?\n[ \t]*){2,}""")
LINK = re.compile(
    r"^(?:but|however|unless|except|nevertheless|although|yet|despite|only if|subject to|instead|its|this|these|it|they|that|such|the latter)\b",
    re.I,
)


def segments(text):
    """Approximate prose boundaries. Never remove an internal character."""
    a = 0
    pieces = []
    for m in BOUNDARY.finditer(text):
        b = a + len(text[a : m.end()].rstrip())
        if b > a:
            pieces.append((a, b))
        a = m.end()
    if text[a:].strip():
        pieces.append((a, len(text.rstrip())))
    return pieces


def expand(text, a, b, neighbors=True):
    if not (0 <= a < b <= len(text)):
        raise ValueError("Invalid source interval")
    parts = segments(text)
    relevant = [i for i, (left, right) in enumerate(parts) if right > a and left < b]
    if not relevant:
        return a, b
    i, j = relevant[0], relevant[-1]
    if neighbors:
        if i and LINK.match(text[slice(*parts[i])].lstrip()):
            i -= 1
        if j + 1 < len(parts) and LINK.match(text[slice(*parts[j + 1])].lstrip()):
            j += 1
    return min(a, parts[i][0]), max(b, parts[j][1])
