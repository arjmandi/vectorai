"""Partition into sentence candidates. Every retained interval refers to original characters."""

import re
from dataclasses import dataclass

END = re.compile(r"""[.!?…][’'”")\]}»]*$""")
SHORT = re.compile(
    r"(?i)^(?:dr|mr|mrs|ms|messrs|st|sr|jr|rev|prof|capt|col|gen|maj|vol|mme|mlle|vs|etc|fig|[a-z]|\w(?:\.\w)+)\.$"
)
NEXT = re.compile(r"""^[‘'“"(\[{«—–-]*[A-ZÀ-Þ0-9]""")


def segments(text):
    """Natural breaks outside common abbreviations. No token is discarded."""
    words = list(re.finditer(r"\S+", text))
    if not words:
        raise ValueError("Empty paragraph")
    starts = [0]
    for k in range(1, len(words)):
        a, b = words[k - 1].group(), words[k].group()
        if a.lower() == "no." and b[0].isdigit():
            continue
        if END.search(a) and not SHORT.match(a) and NEXT.match(b):
            starts.append(k)
    starts.append(len(words))
    return [
        (words[i].start(), words[j - 1].end(), j - i)
        for i, j in zip(starts[:-1], starts[1:], strict=True)
    ]


@dataclass(frozen=True)
class Paragraph:
    text: str
    spans: tuple
    words: tuple
    content: tuple

    @classmethod
    def from_text(cls, s):
        spans = tuple(segments(s))
        return cls(s, spans, tuple(n for _, _, n in spans), tuple(s[a:b] for a, b, _ in spans))

    def quote(self, i, j):
        if not 0 <= i < j <= len(self.spans):
            raise ValueError("Invalid source slice")
        return self.text[self.spans[i][0] : self.spans[j - 1][1]]

    def intervals(self, flags):
        if len(flags) != len(self.spans):
            raise ValueError("Wrong number of sentences")
        k = None
        result = []
        for j, yes in enumerate([*flags, False]):
            if yes and k is None:
                k = j
            if not yes and k is not None:
                result.append((k, j))
                k = None
        return tuple(result)


def show(document, flags):
    """Ellipses identify omitted text. They add input tokens, never source words."""
    spans = document.intervals(flags)
    if not spans:
        return ""
    center = " […] ".join(document.quote(i, j) for i, j in spans)
    return ("[…] " if spans[0][0] else "") + center + (" […]" if spans[-1][1] < len(flags) else "")
