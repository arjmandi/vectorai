"""Literal reading units and chapter ranges with offsets into a single UTF-8 edition."""

import re
from dataclasses import dataclass

import numpy as np

TOKEN = re.compile(r"\S+")
FINAL = re.compile(r"""[.!?…]+['"”’)\]}_]*$""")
INITIAL = re.compile(r"^(?:[A-Za-z]\.)+$")
ABBR = set(
    "mr. mrs. ms. miss. dr. rev. hon. prof. mad. m. mme. mlle. st. sen. gen. capt. jr. sr. viz. i.e. e.g. vol. pp. no. col. sir. vs. fig. mt. jan. feb. mar. apr. jun. jul. aug. sep. oct. nov. dec.".split()
)


def tokens(text):
    return [m.span() for m in TOKEN.finditer(text)]


def intervals(text, names):
    """Match normalized *whole whitespace tokens*. Never match a proper part of one."""
    words = text.split()
    if not words:
        raise ValueError("Empty volume")
    starts = {0: 0}
    p = 0
    for j, w in enumerate(words):
        p += len(w) + 1
        starts[p] = j + 1
    full = " " + " ".join(words) + " "
    out = []
    for s in names:
        key = " " + " ".join(s.split()) + " "
        i = full.find(key)
        if i < 0:
            out.append(None)
        elif full.find(key, i + 1) >= 0:
            out.append(False)
        else:
            out.append((starts[i], starts[i + len(key) - 1]))
    return out


@dataclass
class Edition:
    text: str
    spans: np.ndarray
    begin: np.ndarray
    end: np.ndarray
    paragraphs: np.ndarray
    section: np.ndarray
    ranges: list

    def __len__(self):
        return len(self.begin)

    @property
    def costs(self):
        return self.end - self.begin

    def units(self):
        return [
            self.text[self.spans[a, 0] : self.spans[b - 1, 1]]
            for a, b in zip(self.begin, self.end, strict=True)
        ]

    @classmethod
    def parse(cls, text, chapters=()):
        """Chapter intervals are sorted disjoint word ranges. Gaps remain first-class text."""
        spans = np.array(tokens(text), dtype="i")
        n = len(spans)
        if not n:
            raise ValueError("Empty volume")
        cuts = []
        last = 0
        for a, b in chapters:
            if (
                not isinstance(a, (int, np.integer))
                or not isinstance(b, (int, np.integer))
                or not (last <= a < b <= n)
            ):
                raise ValueError("Check chapter boundaries")
            if a > last:
                cuts.append((last, a, False))
            cuts.append((a, b, True))
            last = b
        if n > last:
            cuts.append((last, n, False))
        stop = []
        part = []
        ranges = []
        seq = []
        words = text.split()
        ends = spans[:, 1].tolist()
        starts = spans[:, 0].tolist()
        for k, (a, b, assigned) in enumerate(cuts):
            lo = len(stop)
            for i in range(a, b):
                w = words[i]
                paragraph = i + 1 == b or text[ends[i] : starts[i + 1]].count("\n") >= 2
                if paragraph or (
                    FINAL.search(w) and w.lower() not in ABBR and not INITIAL.fullmatch(w)
                ):
                    stop.append(i + 1)
                    part.append(paragraph)
                    seq.append(k)
            ranges.append((lo, len(stop), assigned))
        return cls(
            text,
            spans,
            np.array([0, *stop[:-1]]),
            np.asarray(stop),
            np.asarray(part, bool),
            np.asarray(seq),
            ranges,
        )

    def excerpts(self, selected):
        ids = np.asarray(sorted(selected), int)
        if not len(ids):
            return []
        if min(ids) < 0 or max(ids) >= len(self) or not (np.diff(ids) > 0).all():
            raise ValueError("Invalid source selection")
        parts = []
        for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
            s = int(self.spans[self.begin[run[0]], 0])
            t = int(self.spans[self.end[run[-1]] - 1, 1])
            if len(ids) == len(self):
                s, t = 0, len(self.text)
            parts.append(dict(start=s, end=t, text=self.text[s:t]))
        return parts
