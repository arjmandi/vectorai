"""Reference evaluation of visible text with source addresses and scope checks."""

from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import LCSseq

from .overview import BUDGETS, overlap, tokens
from .quotations import NEGATION
from .scope import cues


@dataclass
class View:
    text: str
    score: tuple
    visible: dict
    stats: dict


class Record:
    """Compare old sentence readers and new word readers under one measurement."""

    def __init__(self, row, body, reference):
        self.row = row
        self.body = body
        self.target = list(map(tokens, reference))
        self.negative = set()
        self.address = []
        self.flags = {}
        self.broad = {}
        self.cache = {}
        self.stats = {}
        for i, (s, start) in enumerate(zip(row["sentences"], row["offsets"], strict=True)):
            if body[start : start + len(s)] != s:
                raise ValueError("Body does not match normalized manuscript")
            if NEGATION.search(s):
                self.negative.add(i)
            words = s.split()
            locations = {}
            a = start
            for w in words:
                locations[a] = w
                a += len(w) + 1
            if a != start + len(s) + 1:
                raise ValueError("Text must be whitespace normalized")
            self.address.append(locations)

    def metadata(self, i):
        if i not in self.flags:
            words = list(self.address[i].values())
            self.flags[i] = {
                a for a, take in zip(self.address[i], cues(words), strict=True) if take
            }
            self.broad[i] = {
                a for a, take in zip(self.address[i], cues(words, True), strict=True) if take
            }
        return self.flags[i], self.broad[i]

    def sentence(self, path):
        return tuple(
            tuple(
                (
                    int(i),
                    int(self.row["offsets"][i]),
                    int(self.row["offsets"][i]) + len(self.row["sentences"][i]),
                )
                for i in view
            )
            for view in path
        )

    def view(self, k, quotes):
        key = k, quotes
        if key in self.cache:
            return self.cache[key]
        visible = {}
        included = set()
        partial = 0
        complete = 0
        snippets = []
        last = -1
        for i, a, b in quotes:
            words = self.address[i]
            if not (
                a > last
                and a in words
                and a < b <= len(self.body)
                and (a == 0 or self.body[a - 1].isspace())
                and (b == len(self.body) or self.body[b].isspace())
            ):
                raise ValueError("Invalid source interval")
            fragment = self.body[a:b]
            picked = {u: w for u, w in words.items() if a <= u < b}
            if " ".join(picked.values()) != fragment:
                raise ValueError("Source mismatch")
            visible.update(picked)
            included.add(i)
            partial += len(picked) < len(words)
            complete += int(fragment.endswith((".", "?", "!")))
            snippets.append(fragment)
            last = b
        if len(visible) > BUDGETS[k]:
            raise ValueError("Excessive number of words")
        missing = 0
        extended = 0
        for i in included:
            original, wide = self.metadata(i)
            missing += len(original - visible.keys())
            extended += len(wide - visible.keys())
        neg = self.negative & included
        broken = sum(not self.address[i].keys() <= visible.keys() for i in neg)
        s = " ".join(snippets)
        stats = dict(
            empty=int(not len(visible)),
            runs=len(quotes),
            partial=partial,
            punct=complete,
            omitted=missing,
            extended_missing=extended,
            negative=len(neg),
            broken=broken,
        )
        v = View(s, overlap(tokens(s), self.target[k]), visible, stats)
        self.cache[key] = v
        return v

    def metrics(self, path):
        if len(path) != 3:
            raise ValueError("Three levels required")
        p = [self.view(j, q) for j, q in enumerate(path)]
        value = np.asarray([u.score for u in p])
        z = [v.visible.keys() for v in p]
        size = list(map(len, z))
        drops = [len(z[i] - z[i + 1]) for i in (0, 1)]
        out = dict(
            macro=value[:, 2].mean(),
            short=value[0, 2],
            medium=value[1, 2],
            long=value[2, 2],
            r1=value[:, 0].mean(),
            r2=value[:, 1].mean(),
            unique=len(z[0] | z[1] | z[2]),
            lost_words=sum(drops),
            lost_first=drops[0],
            lost_middle=drops[1],
            transitions=sum(h > 0 for h in drops),
            **{f"words_{j}": size[j] for j in range(3)},
            **{f"runs_{j}": v.stats["runs"] for j, v in enumerate(p)},
        )
        out.update({k: sum(v.stats[k] for v in p) for k in p[0].stats})
        return out

    def opening_order(self, path):
        words = {}
        score = []
        for j, q in enumerate(path):
            v = self.view(j, q)
            words.update(v.visible)
            if set(words) != set(v.visible):
                raise ValueError("A dropped address changes the final text")
            s = " ".join(words.values())
            score.append(overlap(tokens(s), self.target[j])[2])
        return score

    def ceiling(self, indices, level):
        positions = [self.address[i] for i in indices]
        flat = [tokens(w) for p in positions for w in p.values()]
        y = self.target[level]
        hit = LCSseq.similarity([w for g in flat for w in g], y)
        upper = min(hit, sum(sorted(map(len, flat), reverse=True)[: BUDGETS[level]]))
        return 2 * upper / max(1, len(y) + upper), hit / max(1, len(y))

    def guard(self, indices):
        all_neg = len(self.negative)
        invited = self.negative & set(indices)
        return dict(
            total_negative=all_neg,
            invited_negative=len(invited),
            excluded_negative=all_neg - len(invited),
            too_long_short=sum(len(self.address[i]) > BUDGETS[0] for i in invited),
        )
