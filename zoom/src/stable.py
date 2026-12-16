"""Optimal canonical prefill endpoints for a known ordered list with one mutable cache."""

from dataclasses import dataclass
from functools import lru_cache

from .prefix_order import prefix


@dataclass(frozen=True)
class Price:
    cap: int
    grid: int
    fee: int
    token: int = 1
    pair: int = 0

    def __post_init__(self):
        if (
            any(type(x) is not int for x in vars(self).values())
            or min(self.cap, self.grid) < 1
            or self.cap % self.grid
            or min(self.fee, self.token, self.pair) < 0
        ):
            raise ValueError("Check alignment, capacity and integer prices")

    def total(self, n):
        return self.token * n + self.pair * (n * (n + 1) // 2)

    def cost(self, tokens, pairs, calls):
        return self.token * tokens + self.pair * pairs + self.fee * calls


@dataclass(frozen=True)
class Segment:
    indices: tuple
    begin: int
    depth: int
    ends: int
    runs: int
    children: tuple


@dataclass(frozen=True)
class Result:
    paths: tuple
    retained: tuple
    tokens: int
    pairs: int
    calls: int
    cost: int


def check(seqs):
    if not seqs or any(len(x) < 1 for x in seqs):
        raise ValueError("Every prompt must have a last token")


def tree(seqs):
    """Compress unary paths. The returned indexed nodes never include private last tokens."""
    check(seqs)
    nodes = []

    def build(indices, begin):
        d = begin
        bound = min(len(seqs[i]) - 1 for i in indices)
        while d < bound and all(seqs[i][d] == seqs[indices[0]][d] for i in indices[1:]):
            d += 1
        groups = {}
        ends = 0
        for i in indices:
            if len(seqs[i]) == d + 1:
                ends += 1
            else:
                groups.setdefault(seqs[i][d], []).append(i)
        children = tuple(build(tuple(ids), d) for ids in groups.values())
        runs = 1 + sum(i + 1 != j for i, j in zip(indices, indices[1:], strict=False))
        nodes.append(Segment(indices, begin, d, ends, runs, children))
        return len(nodes) - 1

    build(tuple(range(len(seqs))), 0)
    return nodes


def charge(seqs, paths, price, cold=False, validate=True):
    """Bill by request, independently of planning. Endpoints include the final block."""
    check(seqs)
    retained = []
    prev = ()
    prev_path = ()
    tokens = pairs = calls = 0
    for i, (prompt, path) in enumerate(zip(seqs, paths, strict=True)):
        n = len(prompt)
        if (
            not path
            or path[-1] != n
            or any(type(x) is not int for x in path)
            or any(not 0 < x - y <= price.cap for y, x in zip((0, *path[:-1]), path, strict=True))
            or any(x % price.grid for x in path[:-1])
        ):
            raise ValueError("Invalid endpoints")
        if validate:
            for j in range(i):
                common = min(n - 1, len(seqs[j]) - 1, prefix(prompt, seqs[j]))
                if tuple(t for t in path if t <= common) != tuple(
                    t for t in paths[j] if t <= common
                ):
                    raise ValueError("Inconsistent cut at a common proper prefix")
        keep = skips = 0
        if not cold:
            for x, y in zip(prev_path[:-1], path[:-1], strict=False):
                if x != y or prev[keep:x] != prompt[keep:x]:
                    break
                keep = x
                skips += 1
        retained.append(keep)
        tokens += n - keep
        pairs += (n - keep) * (n + keep + 1) // 2
        calls += len(path) - skips
        prev = prompt
        prev_path = path
    return Result(
        tuple(paths), tuple(retained), tokens, pairs, calls, price.cost(tokens, pairs, calls)
    )


def fixed(seqs, price, width=None, cold=False):
    width = price.cap if width is None else width
    if type(width) is not int or width < 1 or width % price.grid or width > price.cap:
        raise ValueError("Incompatible fixed grid")
    paths = tuple((*range(width, len(p), width), len(p)) for p in seqs)
    return charge(seqs, paths, price, cold)


def free(seqs, price):
    """Relax all alignment and canonical endpoint constraints. Keep at most n-1 positions."""
    check(seqs)
    keep = (0, *(min(len(y) - 1, prefix(x, y)) for x, y in zip(seqs, seqs[1:], strict=False)))
    tokens = pairs = calls = 0
    for x, k in zip(seqs, keep, strict=True):
        n = len(x)
        tokens += n - k
        pairs += (n - k) * (n + k + 1) // 2
        calls += (n - k + price.cap - 1) // price.cap
    return Result((), keep, tokens, pairs, calls, price.cost(tokens, pairs, calls))


def optimal(seqs, price):
    nodes = tree(seqs)
    cap, grid = price.cap, price.grid

    @lru_cache(None)
    def value(index, last):
        v = nodes[index]
        if not 0 <= v.begin - last < cap or last % grid:
            raise ValueError("Invalid incoming block state")
        q = (v.depth - last) // cap
        end = last + q * cap
        far = v.depth - v.depth % grid
        options = [(end, q)]
        if far > max(v.begin, end):
            options.append((far, q + 1))
        choices = []
        for cut, count in options:
            cost = v.runs * (price.total(cut) - price.total(last) + count * price.fee)
            cost += v.ends * (price.total(v.depth + 1) - price.total(cut) + price.fee)
            cost += sum(value(child, cut)[0] for child in v.children)
            choices.append((cost, cut))
        return min(choices)

    paths = [[] for _ in seqs]

    def make(index, last):
        node = nodes[index]
        _, cut = value(index, last)
        steps = list(range(last + cap, cut + 1, cap))
        if (cut - last) % cap:
            steps.append(cut)
        for i in node.indices:
            paths[i].extend(steps)
        for child in node.children:
            make(child, cut)

    root = len(nodes) - 1
    optimum = value(root, 0)[0]
    make(root, 0)
    result = charge(seqs, tuple((*p, len(x)) for p, x in zip(paths, seqs, strict=True)), price)
    value.cache_clear()
    if result.cost != optimum:
        raise ArithmeticError("Independent bill disagrees with tree recurrence")
    return result
