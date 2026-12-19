"""Monotone source-word closures, independent of questions, answers and neural features."""

import re
from dataclasses import dataclass

import numpy as np

NEG = re.compile(
    r"\b(?:not|no|never|neither|nor|none|cannot|nobody|nothing|nowhere|without|unless"
    r"|except|excepting|nought|naught|nay|nowise|ne['’‘ʼ]er|shant|wont|cant|dont|doesnt"
    r"|didnt|isnt|arent|wasnt|werent|havent|hadnt|hasnt|neednt|mustnt|couldnt|shouldnt|wouldnt"
    r"|hardly|barely|seldom|rarely|scarcely|forbid(?:s|den)?|declin(?:e|ed|es|ing)"
    r"|den(?:y|ied|ies|ying|ial)|refus(?:e|ed|es|ing|al)|lack(?:s|ed|ing)?"
    r"|fail(?:s|ed|ing|ure)?|prohibit(?:s|ed|ing)?|impossible|untrue|false)\b"
    r"|n['’‘ʼ‛\x60´＇]t\b",
    re.I,
)
ABBR = frozenset(
    "mr mrs ms mme mm mmes messrs miss dr prof capt col lt cmdr rev gen gov maj sen rep hon jr sr esq st mt ft no vol pp fig ch co ltd viz vs jan feb mar apr jun jul aug sep sept oct nov dec etc e.g i.e".split()
)
TAIL = "\"»'’”)]}›*_~"
HEAD = "\"«'‘“([{‹*_~—–-"
OUTER = re.compile(r"[_*~\u00ad]")
INITIAL = re.compile(r"^(?:[^\W\d_]\.)+[^\W\d_]?$", re.U)


def marker(word):
    return bool(NEG.search(word) or (OUTER.search(word) and NEG.search(OUTER.sub("", word))))


def ends(word, nxt):
    core = word.rstrip(TAIL)
    if not core or core[-1] not in ".?!…":
        return False
    if core[-1] == ".":
        base = core.lstrip(HEAD)[:-1]
        if (len(base) == 1 and base.isalpha()) or base.lower() in ABBR or INITIAL.fullmatch(base):
            return False
    follow = nxt.lstrip(HEAD)
    return not follow or not follow[0].islower()


@dataclass(frozen=True)
class Guard:
    bounds: np.ndarray
    cue: np.ndarray
    blocked: np.ndarray
    sentence: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def make(cls, words):
        n = len(words)
        if n < 1 or any(not v or any(c.isspace() for c in v) for v in words):
            raise ValueError("Expected whitespace source words")
        cues = np.fromiter((marker(w) for w in words), bool, count=n)
        limits = np.array(
            [0, *[i + 1 for i in range(n - 1) if ends(words[i], words[i + 1])], n], "i"
        )
        group = np.repeat(np.arange(len(limits) - 1, dtype="i"), np.diff(limits))
        protected = np.logical_or.reduceat(cues, limits[:-1])
        offsets = np.arange(n + 1, dtype="i")
        left, right = offsets.copy(), offsets.copy()
        flag = protected[group]
        left[:-1] = np.where(flag, limits[group], left[:-1])
        right[1:] = np.where(flag, limits[group + 1], right[1:])
        if not (np.all(left[right] == right) and np.all(right[left] == left)):
            raise ArithmeticError("Inconsistent protection")
        return cls(limits, cues, protected, group, left, right)

    @classmethod
    def from_shelf(cls, shelf):
        words = [w for p in shelf.chunks for w in p.split()]
        if len(words) != shelf.n:
            raise ValueError("Source coordinates changed")
        return cls.make(words)

    def close(self, a, b, all_sentences=False):
        if not 0 <= a < b <= len(self.cue):
            raise ValueError("Out-of-range quotation")
        if all_sentences:
            return int(self.bounds[self.sentence[a]]), int(self.bounds[self.sentence[b - 1] + 1])
        return int(self.left[a]), int(self.right[b])

    def inspect(self, runs):
        """Independent check of merged word coverage, including any passage breaks."""
        n = len(self.cue)
        hit = {}
        partial = 0
        markers = 0
        shown = 0
        end = 0
        for a, b in runs:
            if not end <= a < b <= n:
                raise ValueError("Invalid run order")
            end = b
            shown += b - a
            markers += int(self.cue[a:b].sum())
            for s in range(self.sentence[a], self.sentence[b - 1] + 1):
                hit[s] = hit.get(s, 0) + min(b, self.bounds[s + 1]) - max(a, self.bounds[s])
        lost = 0
        covered = 0
        for s, count in hit.items():
            cut = int(count < self.bounds[s + 1] - self.bounds[s])
            partial += cut
            if self.blocked[s]:
                lost += cut
                covered += 1
        return dict(
            words=int(shown),
            sentences=len(hit),
            guarded=covered,
            partial=partial,
            broken=lost,
            markers=markers,
        )

    def certificates(self):
        return dict(
            words=len(self.cue),
            markers=int(self.cue.sum()),
            sentences=len(self.blocked),
            guarded=int(self.blocked.sum()),
            protected_words=int(self.blocked[self.sentence].sum()),
            longest=int(np.diff(self.bounds)[self.blocked].max(initial=0)),
        )


def spread(runs):
    """Sort and coalesce touching word runs in the book's immutable coordinate system."""
    out = []
    for a, b in sorted((int(u), int(v)) for u, v in runs):
        if a < 0 or b <= a:
            raise ValueError("Empty quotation")
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return tuple(out)


def contains(wider, earlier):
    cover = spread(wider)
    return all(any(u <= a and b <= v for u, v in cover) for a, b in spread(earlier))
