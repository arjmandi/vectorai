"""Fast paths before invoking a learned graph. Inputs are supplied articles and prior observations."""

from .fact_labels import bare
from .fact_queries import Forms
from .two_titles import normalized

POLICIES = ("observe", "ground", "single", "unique", "cautious", "alias", "author")


def simple(t, doc, role, remaining, registry):
    """Sets of anchors proposed by prior observations or explicit mentions."""
    known = tuple(u for u, n in registry.targets(t, role) if u in remaining)
    known = known[0] if len(known) == 1 else ""
    src = normalized(" ".join(doc))
    exact = []
    alias = []
    for u in remaining:
        token = bare(u)
        if len(token.strip()) >= 3 and token in src:
            exact.append(u)
        elif any(len(w) >= 4 and normalized(w) in src for w, n in registry.tags(u)):
            alias.append(u)
    named = exact[0] if len(exact) == 1 else ""
    resolved = (exact or alias)[0] if len(exact) + len(alias) == 1 else ""
    conservative = bool(named and len(bare(named).strip().split()) >= 2)
    return dict(
        observe=known,
        ground=known if known == named else "",
        single=named,
        unique=known or named,
        cautious=known or (named if conservative else ""),
        alias=known or resolved,
        author=known or named or resolved,
    )


def choices(frame, table, registry):
    out = dict.fromkeys(POLICIES, ())
    if not frame.count:
        return out
    lower = {t.lower() for t in frame.named}
    if sum(t.lower() in lower for t in table) != len(frame.named):
        return out
    if not frame.right:
        return dict.fromkeys(POLICIES, frame.named)
    rest = tuple(t for t in table if t not in frame.named)
    separate = [simple(t, table[t], frame.left, rest, registry) for t in frame.named]
    for policy in POLICIES:
        names = tuple(s[policy] for s in separate)
        if not all(names) or len(set(names)) != len(names):
            continue
        out[policy] = frame.named + names
    return out


class Router:
    def __init__(self, forms: Forms, history, backup, method="unique"):
        self.forms = forms
        self.history = history
        self.backup = backup
        self.method = method

    def choose(self, questions):
        from .two_titles import collapse

        tables = [dict(zip(*collapse(q), strict=True)) for q in questions]
        specs = [self.forms.match(q.question, a) for q, a in zip(questions, tables, strict=True)]
        names = [
            choices(f, t, self.history)[self.method] for f, t in zip(specs, tables, strict=True)
        ]
        needs = [i for i, d in enumerate(names) if not d]
        if needs:
            targets = self.backup([questions[i] for i in needs])
            for i, received in zip(needs, targets, strict=True):
                names[i] = received
        return specs, names, needs
