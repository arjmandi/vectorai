"""Prefix planning under user-specific precedence and irreversible reveal constraints.

A row contains the *additions* at each level, not the cumulative views.
Each identifier is a distinct, positive-cost, indivisible source block.
"""

import heapq
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Plan:
    paths: tuple
    order: tuple
    saved: int
    upper: int
    exact: bool


def prefix(a, b):
    for k, (i, j) in enumerate(zip(a, b, strict=False)):
        if i != j:
            return k
    return min(len(a), len(b))


def available(row, used):
    for level in row:
        if not level <= used:
            return level - used
    return frozenset()


def common(rows, seen=()):
    """Maximal feasible shared prefix for arbitrary sequences of unordered levels."""
    if not rows:
        raise ValueError("An empty cluster has no common alphabet")
    result = list(seen)
    used = frozenset(result)
    while True:
        candidates = available(rows[0], used)
        for row in rows[1:]:
            if not candidates:
                break
            candidates = candidates.intersection(available(row, used))
        if not candidates:
            return tuple(result)
        result.extend(sorted(candidates))
        used = used.union(candidates)


class Reveals:
    def __init__(self, rows, weights):
        self.rows = tuple(tuple(frozenset(s) for s in r) for r in rows)
        self.n = len(self.rows)
        if not self.n or not all(self.rows):
            raise ValueError("Require one or more levels per question")
        self.sets = tuple(frozenset().union(*r) for r in self.rows)
        if any(len(s) != sum(map(len, r)) for r, s in zip(self.rows, self.sets, strict=True)):
            raise ValueError("A paragraph may enter only once")
        items = frozenset().union(*self.sets)
        self.weights = {k: int(weights[k]) for k in items}
        if any(self.weights[k] <= 0 or self.weights[k] != weights[k] for k in items):
            raise ValueError("Prices must be positive integers")
        self.first = tuple(r[0] for r in self.rows)
        self.index = tuple(range(self.n))
        self.base = sum(map(self.price, self.sets))

    def price(self, items):
        return sum(map(self.weights.__getitem__, items))

    def check(self, paths):
        if len(paths) != self.n:
            raise ValueError("Missing or repeated question")
        for r, p in zip(self.rows, paths, strict=True):
            i = 0
            for s in r:
                if set(p[i : i + len(s)]) != s:
                    raise ValueError("A release boundary moved")
                i += len(s)
            if i != len(p):
                raise ValueError("Unexpected passages")
        return paths

    def natural(self, frequency=False, weighted=False):
        count = Counter(k for s in self.sets for k in s)

        def key(k):
            return (-count[k] * (self.weights[k] if weighted else 1), k)

        return tuple(
            tuple(i for level in row for i in sorted(level, key=key if frequency else None))
            for row in self.rows
        )

    def gain(self, paths, order=None, serial=True):
        """Tokens saved between questions. The within-question gain is already in self.base."""
        self.check(paths)
        order = self.index if order is None else tuple(order)
        if sorted(order) != list(self.index):
            raise ValueError("Invalid service order")
        result = 0
        for a, b in zip(order, order[1:], strict=False):
            j = prefix(paths[a], paths[b])
            if serial:
                j = min(j, len(self.first[b]))
            result += self.price(paths[b][:j])
        return result

    def sorted_gain(self, paths):
        return self.gain(paths, sorted(self.index, key=paths.__getitem__), serial=False)

    def _emit(self, tree, serial=False):
        emitted = [None] * self.n
        order = []

        def walk(node, head):
            cluster, left, right = node
            if len(cluster) == 1:
                k = cluster[0]
                order.append(k)
                emitted[k] = common((self.rows[k],), head)
                return
            rows = tuple(
                self.rows[k] if not serial or t == 0 else (self.first[k],)
                for t, k in enumerate(cluster)
            )
            head = common(rows, head)
            walk(left, head)
            walk(right, head)

        walk(tree, ())
        return self.check(tuple(emitted)), tuple(order)

    def consecutive(self):
        """All four levels of one request must finish before the next request can start."""
        n = self.n
        score = [[0] * n for _ in range(n)]
        cuts = [[0] * n for _ in range(n)]
        boundary = 0
        for start, row in enumerate(self.rows):
            eligible = self.sets[start]
            for j in range(start + 1, n):
                eligible = eligible & self.first[j]
                if not eligible:
                    break
                total = 0
                for level in row:
                    total += self.price(level & eligible)
                    if not level <= eligible:
                        break
                if total == 0:
                    break
                score[start][j] = total
                if j == start + 1:
                    boundary += total
        for width in range(1, n):
            for i in range(n - width):
                j = i + width
                k = max(range(i, j), key=lambda p, i=i, j=j: score[i][p] + score[p + 1][j])
                score[i][j] += score[i][k] + score[k + 1][j]
                cuts[i][j] = k

        def tree(i, j):
            if i == j:
                return (i,), None, None
            p = cuts[i][j]
            return self.index[i : j + 1], tree(i, p), tree(p + 1, j)

        paths, order = self._emit(tree(0, n - 1), True)
        actual = self.gain(paths, order)
        if not actual == score[0][-1] <= boundary or order != self.index:
            raise ArithmeticError("Inconsistent interval decomposition")
        return Plan(paths, order, actual, boundary, True)

    def movable(self, limit=12):
        """Allow merging users below the same prefix and serving in trie order.

        Independent components are optimized exactly up to limit, otherwise
        compare a feasible greedy hierarchy with a spanning-forest bound.
        """
        if not 0 <= limit <= 16:
            raise ValueError("Invalid subset cap")

        def shared(cluster):
            return self.price(common(tuple(self.rows[i] for i in cluster)))

        pairs = []
        parent = list(self.index)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i in self.index:
            for j in range(i):
                weight = shared((j, i))
                if weight:
                    pairs.append((-weight, j, i))
        potential = 0
        for negative, i, j in sorted(pairs):
            a, b = find(i), find(j)
            if a != b:
                parent[a] = b
                potential -= negative
        groups = {}
        edges = {}
        for i in self.index:
            groups.setdefault(find(i), []).append(i)
        for neg, i, j in pairs:
            edges.setdefault(find(i), []).append((neg, i, j))

        def exact(component):
            @lru_cache(maxsize=None)
            def opt(bits):
                unit = bits & -bits
                if bits == unit:
                    return 0, ((component[bits.bit_length() - 1],), None, None)
                remainder = bits ^ unit
                subset = remainder
                value = -1
                while subset:
                    a, one = opt(bits ^ subset)
                    b, two = opt(subset)
                    if a + b > value:
                        value, left, right = a + b, one, two
                    subset = (subset - 1) & remainder
                whole = left[0] + right[0]
                return value + shared(whole), (whole, left, right)

            result = opt((1 << len(component)) - 1)
            opt.cache_clear()
            return result

        def greedy(component, links):
            heap = list(links)
            heapq.heapify(heap)
            nodes = {i: ((i,), None, None) for i in component}
            acc = 0
            idx = self.n
            while heap:
                neg, i, j = heapq.heappop(heap)
                if i not in nodes or j not in nodes:
                    continue
                a, b = nodes.pop(i), nodes.pop(j)
                group = a[0] + b[0]
                acc -= neg
                for k, other in nodes.items():
                    w = shared(group + other[0])
                    if w:
                        heapq.heappush(heap, (-w, k, idx))
                nodes[idx] = (group, a, b)
                idx += 1
            return acc, join(list(nodes.values()))

        def join(parts):
            if len(parts) == 1:
                return parts[0]
            cut = len(parts) // 2
            left, right = join(parts[:cut]), join(parts[cut:])
            return left[0] + right[0], left, right

        total = 0
        all_small = True
        forest = []
        for root, part in groups.items():
            if len(part) <= max(1, limit):
                val, tree = exact(tuple(part))
            else:
                val, tree = greedy(part, edges[root])
                all_small = False
            total += val
            forest.append(tree)
        paths, order = self._emit(join(forest))
        real = self.gain(paths, order, serial=False)
        if real < total or real > potential or (all_small and real != total):
            raise ArithmeticError("Hierarchy does not certify these orders")
        return Plan(paths, order, real, potential, all_small or real == potential)
