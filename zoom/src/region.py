"""Price-optimal intervals around a cited anchor. The reader needs only the standard library."""

import math
import re
from bisect import bisect_right
from dataclasses import dataclass

from .atlas import check_limit


@dataclass(frozen=True)
class Block:
    start: int
    end: int
    cost: int
    value: float

    @property
    def rate(self):
        return self.value / self.cost


def pools(sequence, cost, gain):
    """Least concave majorant on one side, with a record of the underlying sentence path."""
    stack = []
    for i in sequence:
        b = Block(i, i + 1, cost[i], gain[i])
        while stack and stack[-1].rate <= b.rate:
            p = stack.pop()
            b = Block(min(p.start, b.start), max(p.end, b.end), p.cost + b.cost, p.value + b.value)
        stack.append(b)
    return stack


class Interval:
    """A fixed anchor plus a sequence of nested intervals, independently of cap requests."""

    def __init__(self, book, chapter, anchor, offset, gain):
        if type(chapter) is not int or not 1 <= chapter < len(book.bounds):
            raise ValueError("Expected a chapter number")
        a, b = book.bounds[chapter]
        if (
            type(anchor) is not int
            or not a <= anchor < b
            or type(offset) is not int
            or not 0 <= offset < book.cost[anchor]
            or len(gain) != len(book.cost)
            or not all(math.isfinite(gain[i]) and gain[i] >= 0 for i in range(a, b))
        ):
            raise ValueError("Invalid starting point or sentence credit")
        self.book = book
        self.chapter = chapter
        self.anchor = anchor
        self.offset = offset
        self.gain = gain
        self.base = a
        self.prefix = [0]
        for x in book.cost[a:b]:
            self.prefix.append(self.prefix[-1] + x)
        self.total = self.prefix[-1]
        left = pools(range(anchor - 1, a - 1, -1), book.cost, gain)
        right = pools(range(anchor + 1, b), book.cost, gain)
        plan = sorted(left + right, key=lambda v: -v.rate)
        self.steps = [Block(anchor, anchor + 1, book.cost[anchor], gain[anchor])]
        self.prices = []
        for item in plan:
            prev = self.steps[-1]
            assert prev.start == item.end or prev.end == item.start
            self.steps.append(
                Block(
                    min(prev.start, item.start),
                    max(prev.end, item.end),
                    prev.cost + item.cost,
                    prev.value + item.value,
                )
            )
            self.prices.append(item.rate)
        self.prices.append(0.0)
        self.costs = [x.cost for x in self.steps]
        self.cache = {}
        assert self.costs[-1] == self.total

    def _boundary(self, p, left):
        """Map one chapter-local word address to a Unicode offset in the original text."""
        i = bisect_right(self.prefix, p) - 1
        j = self.base + i
        if j not in self.cache:
            a, b = self.book.spans[j]
            self.cache[j] = [
                (a + m.start(), a + m.end()) for m in re.finditer(r"\S+", self.book.text[a:b])
            ]
        return self.cache[j][p - self.prefix[i]][0 if left else 1]

    def _words(self, budget, last):
        if not budget:
            return 0, 0
        if last < 0:
            anchor = self.steps[0]
            pad = min(max(0, self.offset - budget // 2), anchor.cost - budget)
            a = self.prefix[self.anchor - self.base] + pad
        else:
            prev = self.steps[last]
            a = self.prefix[prev.start - self.base]
            if last + 1 < len(self.steps) and self.steps[last + 1].start < prev.start:
                a -= budget - prev.cost
        return self._boundary(a, True), self._boundary(a + budget - 1, False)

    def open(self, words, precise=True):
        """Optionally expand into the next transaction one word at a time."""
        b = min(check_limit(words), self.total)
        k = bisect_right(self.costs, b) - 1
        if k < 0:
            used = b if precise else 0
            reward = upper = 0.0
            p = None
        else:
            prev = self.steps[k]
            used = b if precise else prev.cost
            p = self.prices[k]
            upper = prev.value + (b - prev.cost) * p
            reward = prev.value
        lo, hi = self._words(used, k)
        if used and k < 0:
            reward = 0.0
        elif used and used != self.steps[k].cost:
            # Partial admission may already have completed some sentences.
            # Locate the two fully contained endpoints using word indices.
            step = self.steps[k]
            nxt = self.steps[k + 1]
            more = used - step.cost
            indices = (
                range(step.start - 1, nxt.start - 1, -1)
                if nxt.start < step.start
                else range(step.end, nxt.end)
            )
            for i in indices:
                if more < self.book.cost[i]:
                    break
                more -= self.book.cost[i]
                reward += self.gain[i]
        complete = used > 0 and k >= 0 and used == self.steps[k].cost
        anchor = self.book.spans[self.anchor]
        return dict(
            chapter=self.chapter,
            words=used,
            budget=words,
            start=lo if used else None,
            end=hi if used else None,
            anchor_start=anchor[0],
            anchor_end=anchor[1],
            complete_block=complete,
            anchor_visible=k >= 0,
            credit=reward,
            upper=max(reward, upper),
            next_price=p,
            text=self.book.text[lo:hi],
        )
