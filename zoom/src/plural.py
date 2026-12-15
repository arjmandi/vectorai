"""Choose a quotation set without another call to the original reader."""

import re
from dataclasses import dataclass

import numpy as np

from .absence import Request
from .rates import spans

FIXED = (4, 2, 1, 0, -1, -2, -4)
LEVELS = ("single", *FIXED)
JOIN = re.compile(r"(?:\band\b|\bor\b|\bplus\b|\bas well as\b|[,;/&+])", re.I)
COORD = re.compile(r"[\s,;/&+]*(?:(?:and|or|plus|as well as|both)[\s,;/&+]*)?", re.I)
MORE = re.compile(r"\b(?:are|were|have|which|list|names|all|both|many|people)\b", re.I)
UNIT = re.compile(r"\b(?:is|was|has|one|name|person)\b", re.I)
MISSING = -1e3
POLICIES = ("short", "numeric", "full", "alone", "multiple")


def menu(rates):
    if rates.ndim != 2 or rates.shape[1] != 2 or len(rates) == 0:
        raise ValueError("Check endpoint rates")
    raw = rates.ravel()
    order = np.argsort(-raw, kind="stable")
    slope = raw[order]
    if not np.all(slope[::2] == slope[1::2]):
        raise ValueError("An activation should add a pair")
    first = spans(sorted(order[:2]))
    if len(first) != 1:
        raise ArithmeticError("Expected a single fallback")
    proposals = {first}
    for size in range(2, min(len(rates), 8) + 1):
        m = 2 * size
        if m < len(order) and slope[m] == slope[m - 1]:
            continue
        proposals.add(spans(sorted(order[:m])))
    fixed = [first]
    for price in FIXED:
        option = spans(np.flatnonzero(raw > price)) or first
        proposals.add(option)
        fixed.append(option)
    options = tuple(sorted(proposals, key=lambda x: (len(x), x)))
    if options[0] != first:
        raise ArithmeticError("Non-canonical single")
    return options, [options.index(x) for x in fixed], slope[::2]


def values(weights, slopes, option, indices):
    """Fixed numeric features that do not inspect the text."""
    count = len(option)
    high = float(slopes[0])
    active = float(slopes[count - 1])
    extra = float(slopes[count]) if count < len(slopes) else MISSING
    opening = [float(weights[a, 0]) for a, _ in option]
    closing = [float(weights[b - 1, 1]) for _, b in option]
    each = [a + b for a, b in zip(opening, closing, strict=True)]
    lengths = [b - a for a, b in option]
    gaps = [a - j for (_, j), (a, _) in zip(option, option[1:], strict=False)]
    ahead = option[0][0]
    behind = len(weights) - option[-1][1]
    strength = sum(each)
    return (
        count,
        len(weights),
        high,
        active,
        extra,
        active - extra,
        high - active,
        high - extra,
        strength,
        strength - high,
        strength / count,
        *[float(slopes[i]) if i < len(slopes) else MISSING for i in range(1, 6)],
        min(opening),
        max(opening),
        min(closing),
        max(closing),
        sum(opening) / count,
        sum(closing) / count,
        min(each),
        max(each),
        max(each) - min(each),
        sum(lengths),
        max(lengths),
        min(lengths),
        sum(lengths) / count,
        min(gaps, default=-1),
        max(gaps, default=-1),
        sum(gaps),
        gaps.count(0),
        ahead,
        behind,
        (ahead + behind) / len(weights),
        *indices,
    )


def surface(req, addresses):
    """Counts of separators, repeated words, question forms and capitalization."""
    source = req.sentence
    texts = [source[a:b] for a, b in addresses]
    gaps = [source[j:a] for (_, j), (a, _) in zip(addresses, addresses[1:], strict=False)]
    words = [w for s in texts for w in s.split()]
    lower = [w.casefold() for w in words]
    sentence_words = source.split()
    count = len(texts)
    q = req.question
    lengths = list(map(len, texts))
    capital = sum(s[0].isupper() for s in texts)
    digits = sum(s[0].isdigit() for s in texts)
    left_cuts = sum(a > 0 and source[a - 1].isalnum() and source[a].isalnum() for a, _ in addresses)
    right_cuts = sum(
        b < len(source) and source[b - 1].isalnum() and source[b].isalnum() for _, b in addresses
    )
    normalized = [s.casefold() for s in texts]
    subject = set(req.title.casefold().split())
    same_start = len({s[0].casefold() for s in texts})
    return (
        len(source),
        len(sentence_words),
        len(words),
        len(set(lower)),
        len(lower) - len(set(lower)),
        len(normalized) - len(set(normalized)),
        min(lengths),
        max(lengths),
        sum(lengths),
        max(lengths) / max(1, min(lengths)),
        same_start,
        capital,
        digits,
        capital / count,
        digits / count,
        capital == count,
        digits == count,
        sum(w[0].isupper() for w in words),
        sum(w.isupper() for w in words),
        sum(w.isdigit() for w in words),
        left_cuts,
        right_cuts,
        sum(not t[0].isalnum() for t in texts),
        sum(not t[-1].isalnum() for t in texts),
        sum(w in subject for w in lower),
        len(subject & set(lower)),
        len(JOIN.findall(source)),
        sum(bool(JOIN.search(t)) for t in texts),
        sum(bool(JOIN.search(s)) for s in gaps),
        sum(bool(s) and COORD.fullmatch(s) is not None for s in gaps),
        sum(bool(s.strip()) and COORD.fullmatch(s) is not None for s in gaps),
        sum(not s.strip() for s in gaps),
        sum("," in s for s in gaps),
        sum("and" in s.casefold().split() for s in gaps),
        sum(len(s) for s in gaps),
        max(map(len, gaps), default=0),
        sum(len(s.split()) for s in gaps),
        sum("(" in s or ")" in s for s in gaps),
        sum("not" in s.casefold().split() for s in gaps),
        len(q.split()),
        len(MORE.findall(q)),
        len(UNIT.findall(q)),
        sum(w.casefold().endswith("s") for w in q.split() if len(w) > 3),
    )


@dataclass
class Choices:
    rows: np.ndarray
    ptr: np.ndarray
    fixed: np.ndarray
    options: tuple
    numeric: np.ndarray
    extra: np.ndarray

    def features(self, family):
        if family not in POLICIES:
            raise ValueError("Unknown selector")
        keep = np.ones(len(self.options), bool)
        if family == "short":
            keep.fill(False)
            keep[self.fixed[:, (0, LEVELS.index(0))]] = True
        x = self.numeric
        if family != "numeric":
            x = np.concatenate((x, self.extra), axis=1)
        return x[keep], keep

    def pick(self, probability):
        if probability.shape != (len(self.options),) or np.isnan(probability).any():
            raise ValueError("The menu needs one score per candidate")
        return np.fromiter(
            (
                int(i) + int(np.argmax(probability[i:j]))
                for i, j in zip(self.ptr[:-1], self.ptr[1:], strict=True)
            ),
            dtype="l",
        )

    def render(self, selection, n):
        if (
            selection.shape != self.rows.shape
            or np.any(selection < self.ptr[:-1])
            or np.any(selection >= self.ptr[1:])
        ):
            raise IndexError("Selection outside the request menu")
        out = [()] * n
        for row, choice in zip(self.rows, selection, strict=True):
            out[row] = self.options[choice]
        return out


def prepare(requests, view, rejection):
    if len(requests) != view.n:
        raise ValueError("Missing source")
    rows = np.flatnonzero(view.highest > rejection)
    ptr = [0]
    options, numbers, words, fixed = [], [], [], []
    for row in rows:
        q = requests[row]
        if not isinstance(q, Request):
            raise TypeError("Only inference requests enter the feature function")
        i, j = view.ptr[row : row + 2]
        menu_, ranks, slopes = menu(view.prices[i:j])
        by_rank = {}
        for number, item in enumerate(menu_):
            c = tuple((int(view.left[i + a]), int(view.right[i + b - 1])) for a, b in item)
            if number == 0 and c != view.best[row]:
                raise ValueError("First decision changed")
            if any(not (0 <= a < b <= len(q.sentence)) for a, b in c):
                raise ValueError("Mismatched positions")
            # Several wordpieces can occupy one literal Unicode character.
            # Disjoint token spans then need not be disjoint source intervals.
            if any(y > u for (_, y), (u, _) in zip(c, c[1:], strict=False)):
                if number in ranks:
                    raise ValueError("A fixed control would duplicate a source character")
                continue
            by_rank[number] = len(options)
            options.append(c)
            numbers.append(values(view.scores[i:j], slopes, item, [number == r for r in ranks]))
            words.append(surface(q, c))
        fixed.append([by_rank[r] for r in ranks])
        ptr.append(len(options))
    if not len(rows):
        raise ValueError("No accepted training or test requests")
    return Choices(
        rows,
        np.asarray(ptr, "l"),
        np.asarray(fixed, "l"),
        tuple(options),
        np.asarray(numbers, "f"),
        np.asarray(words, "f"),
    )
