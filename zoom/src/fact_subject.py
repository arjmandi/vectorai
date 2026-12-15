"""Choose subject spelling from the title, a prior subject or an incoming quotation."""

from .two_titles import PARENS

MODES = ("memory", "title", "bare", "context", "refer", "follow", "fullword")


def spelling(mode, operation, parts, quotes, default):
    titles = tuple(a.name for a in parts)
    plain = tuple(PARENS.sub("", t).strip() for t in titles)
    if mode == "memory":
        return default
    if mode == "title":
        return titles
    if mode == "bare":
        return plain
    if mode not in MODES:
        raise ValueError(mode)
    if operation != "word":
        return titles
    if mode == "context":
        return default
    if mode == "fullword":
        return plain
    roots = [i for i, a in enumerate(parts) if a.named]
    if len(roots) != 1 or len(parts) != 2 or not quotes[roots[0]]:
        return default
    i = roots[0]
    value = list(default if mode == "refer" else plain)
    value[1 - i] = quotes[i][3]
    return tuple(value)
