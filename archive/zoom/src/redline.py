"""A literal embedding of old lines into a new edition. It carries no semantic guarantee."""

from dataclasses import dataclass

from .follow import locations


def offset(old, new):
    """Only whole, nonempty earlier documents that remain as exact suffixes."""
    if not old or not any(s.strip() for s in old) or len(new) < len(old):
        return None
    d = len(new) - len(old)
    return d if all(x == new[j + d] for j, x in enumerate(old)) else None


@dataclass(frozen=True)
class Map:
    old: dict
    new: dict
    shifts: dict

    @classmethod
    def from_versions(cls, old, new):
        return cls(old, new, {k: offset(v, new.get(k, ())) for k, v in old.items()})

    def compatible(self, name):
        return self.shifts.get(name) is not None

    def covered(self):
        return self.old.keys() == self.new.keys() and all(self.compatible(t) for t in self.old)

    def line(self, name, j):
        if not self.compatible(name) or not 0 <= j < len(self.old[name]):
            raise ValueError("Unpreserved old citation")
        new = j + self.shifts[name]
        if self.old[name][j] != self.new[name][new]:
            raise ValueError("Citation changed")
        return name, new

    def moved(self, shown):
        return tuple(self.line(t, j) for t, j in shown)

    def proof(self, previous):
        """Transport text as a historical statement. Truth in the new version is unknown."""
        locations(previous, self.old)
        answer, spans, support, claims, op = previous
        next_spans = tuple((*self.line(t, j), a, b, v) for t, j, a, b, v in spans)
        out = (answer, next_spans, self.moved(support), claims, op)
        locations(out, self.new)
        return out
