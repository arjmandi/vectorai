"""Choose source intervals without access to any reference or venue."""

from collections import Counter

import numpy as np

from .draft import links, longest
from .overview import STOP, tokens
from .scope import cues

SLOTS = 48
CONCEPT = tuple(
    "we propose introduce present novel new paper method approach problem performance state results experiments contributions work learning data model use show study task analysis first".split()
)


def propose(local, f, limit=SLOTS):
    n = len(local)
    if (
        local.shape != (n, 3)
        or n < 1
        or type(limit) is not int
        or limit < 1
        or not np.isfinite(local).all()
    ):
        raise ValueError("Invalid local forecast")
    rank = np.argsort(-local, axis=0, kind="stable")
    invited = [*range(min(n, 4)), *range(max(0, n - 3), n)]
    if "layout_run" in f:
        left, right = f["layout_run"]
        invited.extend(range(max(0, left - 1), min(n, right + 2, left + 12)))
    # Cycle among the three intentions before truncating.
    invited.extend(int(k) for k in rank.ravel())
    candidates = list(dict.fromkeys(invited))[:limit]
    return np.array(sorted(candidates), dtype="i")


def scan(sentences, title, chosen, local, f, geo):
    """Fixed sentence context, available across all expensive alternatives."""
    n = len(sentences)
    position = np.arange(n)
    rank = np.argsort(np.argsort(-local, axis=0, kind="stable"), axis=0, kind="stable")
    first = np.asarray(f["first_joint"])
    run = f.get("layout_run", (-2, -2))
    loc = np.column_stack(
        [
            position / n,
            np.log1p(position),
            np.log(n - position),
            f["lens"],
            (position >= run[0]) & (position < run[1]),
            position == run[0],
            position == run[1] - 1,
        ]
    )
    context = np.column_stack(
        [
            loc,
            local,
            np.log1p(rank),
            (local - local.mean(0)) / np.maximum(local.std(0), 0.0001),
            first,
            f["layout"],
            geo["dense"][:, :10],
            local[(position - 1).clip(0)],
            local[(position + 1).clip(max=n - 1)],
        ]
    )
    all_tokens = [tokens(s) for s in sentences]
    freq = Counter(x for row in all_tokens for x in row)
    n_sent = Counter(x for row in all_tokens for x in set(row))
    head = set(tokens(title))
    lead = set(word for seq in all_tokens[:6] for word in seq)
    tail = set(word for seq in all_tokens[-6:] for word in seq)
    words = [t for k in chosen for t in sentences[k].split()]
    lens = np.array([len(sentences[k].split()) for k in chosen], "i")
    groups = [tokens(s) for s in words]
    prev = Counter()
    next_ = Counter(t for group in groups for t in group)
    pos = {}
    for i, group in enumerate(groups):
        for w in group:
            pos.setdefault(w, []).append(i)
    x = []
    labels = {}
    repeated = []
    for i, (word, g) in enumerate(zip(words, groups, strict=True)):
        canonical = max(g, key=len) if g else ""
        normalized = word.lower()
        content = [s for s in g if s not in STOP]
        next_.subtract(g)
        x.append(
            [
                len(word),
                len(g),
                len(content),
                len(canonical),
                word[:1].isupper(),
                word.isupper(),
                word.islower(),
                word.isdigit(),
                any(c.isdigit() for c in word),
                word.endswith((".", "!", "?")),
                word.endswith((",", ";", ":")),
                word.startswith(("[", "(")),
                word.endswith(("]", ")")),
                word.startswith(("-", "•", "●")),
                "-" in word,
                "%" in word,
                "/" in word,
                "=" in word,
                "$" in word,
                canonical in STOP,
                canonical in head,
                any(t in head for t in content),
                canonical in lead,
                canonical in tail,
                np.log1p(freq[canonical]),
                np.log1p(n_sent[canonical]),
                np.log1p(prev[canonical]),
                np.log1p(next_[canonical]),
                prev[canonical] == 0,
                next_[canonical] == 0,
                np.log1p(i - pos[canonical][0]) if canonical else 0,
                np.log1p(pos[canonical][-1] - i) if canonical else 0,
                normalized.startswith(("our", "this", "these", "that")),
                canonical.endswith(("ed", "ing")),
                *[canonical == t for t in CONCEPT],
            ]
        )
        prev.update(g)
        same = canonical if canonical and canonical not in STOP else f"@{i}"
        repeated.append(labels.setdefault(same, len(labels)))
    within = np.arange(len(words)) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
    width = np.repeat(lens, lens)
    back = width - 1 - within
    flags = cues(words)
    xp = np.column_stack(
        [
            x,
            within / width,
            back / width,
            np.log1p(within),
            np.log1p(back),
            within == 0,
            back == 0,
            within <= 2,
            back <= 2,
            flags,
        ]
    )
    cp = context[chosen]
    if not np.isfinite(cp).all() or not np.isfinite(xp).all() or max(lens) > 65:
        raise ValueError("Bad context")
    return dict(
        word=xp.astype("f2"),
        sentence=cp.astype("f2"),
        length=lens,
        choice=chosen,
        caution=flags,
        concept=np.array(repeated, "i"),
        size=np.maximum(1, xp[:, 1]).astype("i"),
    ), groups


def targets(groups, refs, lengths):
    result = []
    ends = np.cumsum(lengths) - 1
    for target in refs:
        t = tokens(target)
        a = longest(groups, t)
        b = links(groups, t).scores
        # A sentence boundary never denotes a contiguous excerpt opportunity.
        y = np.stack([a, b], axis=1)
        y[ends, :, 2] = 0.0
        result.append(y)
    z = np.stack(result, axis=2)
    if z.shape != (len(groups), 2, 3, 4) or np.any(z < 0.0) or not np.isfinite(z).all():
        raise ValueError("Check credits")
    return z.astype("f2")
