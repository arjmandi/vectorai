"""Independent address arithmetic for the pinned cached SDPA path. See THEORY.md §595."""

from dataclasses import dataclass

STEP = 512


def key_width(d):
    if d not in (64, 128):
        raise ValueError("Check head width")
    return 32 if d == 64 else 16


def exposed(prior, active, d=128):
    """Count rows with an unchecked future column in one thought-to-be-causal tile loop."""
    if prior < 0 or active < 1:
        raise ValueError("Invalid attention shape")
    b = key_width(d)
    if (prior + active) % b:
        return 0
    return ((active - 1) // 32) * max(0, (-prior) % b - 1)


def explicit_loop(prior, active, d=128):
    """Literal interval calculation to check the closed form without a device."""
    b = key_width(d)
    if prior < 0 or active < 1:
        raise ValueError("Invalid attention shape")
    if active <= 8:
        return []
    out = []
    k = prior + active
    for start in range(0, active, 32):
        limit = (min(k, prior + start + 32) + b - 1) // b
        last_unchecked = (limit - (32 // b) - int(k % b != 0)) * b - 1
        for h in range(start, min(active, start + 32)):
            if prior + h < last_unchecked:
                out.append((h, last_unchecked - prior - h))
    return out


@dataclass(frozen=True)
class Event:
    length: int
    kept: int
    first: int | None
    local: int
    inherited: bool

    @property
    def affected(self):
        return self.first is not None

    @property
    def prompt(self):
        return self.length - self.kept

    @property
    def last(self):
        return 1 + (self.prompt - 1) % STEP


def trace(lengths, d=128):
    """Each step retains a prefix of the previous *prompt*, never its generated tokens."""
    previous = 0
    first = None
    for n, kept in lengths:
        if any(type(x) is not int for x in (n, kept)) or not 0 <= kept < n or kept > previous:
            raise ValueError("Invalid cache trim")
        if first is not None and kept <= first:
            first = None
        inherited = first is not None
        last = 1 + (n - kept - 1) % STEP
        local = exposed(n - last, last, d)
        if local and first is None:
            first = n - last
        yield Event(n, kept, first, local, inherited)
        previous = n


def tally(events):
    return dict(
        calls=len(events),
        warm=sum(e.kept > 0 for e in events),
        local=sum(e.local > 0 for e in events),
        rows=sum(e.local for e in events),
        inherited=sum(e.inherited for e in events),
        both=sum(e.inherited and e.local > 0 for e in events),
        affected=sum(e.affected for e in events),
        full_prompt=sum(e.length for e in events if e.affected),
        new_tokens=sum(e.prompt for e in events if e.affected),
    )
