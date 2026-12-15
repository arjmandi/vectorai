"""Training observations indexed by literal article title and checked visible content."""

from bisect import bisect_right
from dataclasses import dataclass

import orjson
import zstandard as zstd

from .two_coordinates import Surface, visible


def coordinates(surface, line, left, right, sentence):
    if not 0 <= left < right <= len(sentence):
        raise ValueError("Check source range")
    start = surface.boundaries[line] + len(visible(sentence[:left]))
    stop = start + len(visible(sentence[left:right]))
    if (
        start == stop
        or not surface.boundaries[line] <= start < stop <= surface.boundaries[line + 1]
    ):
        raise ValueError("Check visible range")
    return start, stop


def position(surface, lines, a, b):
    """Return original sentence and character positions. Decline a span crossing a boundary."""
    if not 0 <= a < b <= len(surface.compact):
        raise ValueError("Check quotation")
    j = bisect_right(surface.boundaries, a) - 1
    if b > surface.boundaries[j + 1]:
        return None
    ids = [i for i, c in enumerate(lines[j]) if not c.isspace()]
    offset = surface.boundaries[j]
    return j, ids[a - offset], ids[b - 1 - offset] + 1


@dataclass
class Registry:
    answers: dict
    pairs: dict
    aliases: dict

    @classmethod
    def load(cls, path, keep=True):
        with zstd.open(path, "rb") as f:
            data = orjson.loads(f.read())
        return cls(data["answers"] if keep else {}, data["pairs"], data["aliases"])

    def find(self, name, lines, role):
        if name not in self.answers:
            return ()
        table = Surface.from_lines(lines)
        options = self.answers[name].get(table.compact, {}).get(role, ())
        if not options:
            return ()
        # Keep all equally aligned spans for the most frequent label group.
        spans = options[0][0]
        return tuple(v for a, b in spans if (v := position(table, lines, a, b)) is not None)

    def targets(self, source, role):
        return self.pairs.get(source, {}).get(role, ())

    def tags(self, title):
        return self.aliases.get(title, ())


def described(phrase, title, source):
    from .fact_labels import title_score
    from .two_titles import normalized

    term = normalized(phrase)
    body = normalized(" ".join(source[:2]))
    return title_score(title, phrase) + 2 * int(term in body) + int(phrase in " ".join(source[:2]))
