"""Allocate token space across exclusive answer locations. Recover one original interval."""

from dataclasses import dataclass

import numpy as np

from .windows import Windows, positive


@dataclass(frozen=True)
class Piece:
    rank: int
    left: int
    right: int
    mass: float

    @property
    def cost(self):
        # Include the SEP after this piece. The query also has its own CLS and SEP.
        return 1 + self.right - self.left


def alternatives(rank, post, prob, widths, margin=0, weight=0.0):
    options = []
    previous = -1
    for target in sorted(set(widths)):
        place = post.best(target, margin, weight)
        value = prob * place.covered
        if value > previous:
            options.append(Piece(rank, place.start, place.end, float(value)))
            previous = value
    return options


def allocate(items, limit, price=0.0, min_mass=None):
    """Maximize credited probability less a token price, keeping one crop per address."""
    if not isinstance(limit, (int, np.integer)) or limit < 1 or price < 0 or not np.isfinite(price):
        raise ValueError("Invalid budget")
    if min_mass is not None and not 0 <= min_mass <= 1:
        raise ValueError("Invalid target")
    # State is exact spend, so unused budget can never silently become paid work.
    scores = np.full(limit + 1, -np.inf)
    scores[0] = 0.0
    parents = []
    for i, group in enumerate(items):
        y = scores.copy()
        p = np.full(limit + 1, -1, int)
        for k, r in enumerate(group):
            if (
                r.rank != i
                or r.left < 0
                or r.left >= r.right
                or r.mass < 0
                or not np.isfinite(r.mass)
            ):
                raise ValueError("Invalid candidate option")
            step = r.cost
            if step > limit:
                continue
            new = scores[:-step] + r.mass
            use = new > y[step:]
            p[step:][use] = k
            y[step:][use] = new[use]
        scores = y
        parents.append(p)
    scores[0] = -np.inf
    if not np.isfinite(scores).any():
        raise ValueError("No segment fits")
    if min_mass is not None:
        affordable = np.flatnonzero(scores >= min_mass - 1.0e-12)
        spent = int(affordable[0]) if len(affordable) else int(scores.argmax())
    else:
        spent = int((scores - price * np.arange(limit + 1)).argmax())
    answer = []
    for i in reversed(range(len(items))):
        k = parents[i][spent]
        if k >= 0:
            it = items[i][k]
            answer.append(it)
            spent -= it.cost
    if not answer or spent:
        raise ArithmeticError("Invalid traceback")
    return answer[::-1]


def posteriors(raw, method="joint", temperature=1.5):
    out = []
    for x in raw:
        if method == "joint":
            out.append(Windows.posterior(x, temp=temperature))
        elif method == "points":
            out.append(Windows(positive(x.T / temperature).T @ np.array([0.25, 0.25, 0.5])))
        else:
            raise ValueError(method)
    return out


def plan(
    post,
    logits,
    limit=96,
    method="optimal",
    widths=(32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 288),
    price=0.0,
    mass=None,
    shoulder=10,
    weight=1.0,
    order=None,
):
    p = positive(logits)
    if len(p) != len(post) or len(p.shape) != 1:
        raise ValueError("One paragraph probability per posterior")
    ix = np.argsort(-p, kind="stable") if order is None else np.asarray(order)
    if not np.array_equal(np.sort(ix), np.arange(len(post))):
        raise ValueError("Address order is not a permutation")
    if method == "credible":
        if mass is None or shoulder < 0:
            raise ValueError("A coverage threshold and nonnegative context are required")
        # Cover the most likely source span and expose neighbors on either side.
        i = ix[0]
        w = post[i].shortest(mass)
        length = min(w.end - w.start + 2 * shoulder, post[i].n, limit - 1)
        if length < post[i].minimum:
            raise ValueError("Budget is too small")
        start = min(max(0, (w.end + w.start - length) // 2), post[i].n - length)
        value = post[i].values(length)[start]
        return [Piece(int(i), start, start + length, float(p[i] * value))]
    if method == "optimal":
        rows = [alternatives(i, d, p[i], widths, shoulder, weight) for i, d in enumerate(post)]
        answer = allocate(rows, limit, price, mass)
    else:
        if method.startswith("equal"):
            count = min(len(ix), int(method[5:]))
            if count < 1 or limit // count < 31:
                raise ValueError("Budget is too small")
        elif method == "gap":
            bound = min(len(ix), limit // 31)
            if bound < 1:
                raise ValueError("Budget is too small")
            count = 1 if bound == 1 else 1 + int(np.argmax(np.diff(-p[ix[:bound]])))
        elif method == "single":
            count = 1
        else:
            raise ValueError(method)
        answer = []
        for i in ix[:count]:
            w = limit // count - 1
            r = post[i].best(w, shoulder, weight)
            answer.append(Piece(int(i), r.start, r.end, float(r.covered * p[i])))
    by = {z.rank: z for z in answer}
    return [by[i] for i in ix if i in by]


def encode(question, documents, parts, capacity=384):
    """Return token IDs, segment IDs and disjoint address ranges."""
    if not len(question) or not parts or len({p.rank for p in parts}) != len(parts):
        raise ValueError("Need a question and distinct source passages")
    ids = [101, *question, 102]
    q = len(ids)
    slices = []
    for v in parts:
        if not (0 <= v.rank < len(documents) and 0 <= v.left < v.right <= len(documents[v.rank])):
            raise ValueError("Outside source")
        slices.append((len(ids), len(ids) + v.cost - 1, v.rank, v.left))
        ids.extend(documents[v.rank][v.left : v.right])
        ids.append(102)
    if len(ids) > capacity:
        raise ValueError("Excessive context")
    return np.array(ids, dtype="i"), (np.arange(len(ids)) >= q).astype("i"), slices


def cropped(question, words, rank, logit, *, temperature=1.7, limit=382, **options):
    """Encode exactly one question and one aligned, posterior-informed source excerpt."""
    if len(logit) != len(words) or rank < 0:
        raise ValueError("Source and location scores disagree")
    post = Windows.posterior(logit, temp=temperature)
    parts = plan([post], [0.0], limit=min(limit, 382 - len(question)), **options)
    if len(parts) != 1:
        raise ArithmeticError("A single source needs exactly one excerpt")
    x, types, [(a, b, _, left)] = encode(question, [words], parts)
    return x, types, [(a, b, rank, left)]


def decode(logits, ranges, span_limit=30):
    """Return rank, half-open token interval, score, null score and best-alternative gap."""
    x = np.asarray(logits, dtype="f")
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all() or not ranges or span_limit < 1:
        raise ValueError("Invalid logits or source segments")
    sentinel = -np.inf
    best = second = sentinel
    answer = None
    edge = 0
    for start, stop, rank, offset in ranges:
        if not edge < start < stop <= len(x) or rank < 0 or offset < 0:
            raise ValueError("Invalid address map")
        edge = stop
        u = x[start:stop]
        ends = np.lib.stride_tricks.sliding_window_view(
            np.pad(u[:, 1], (0, span_limit - 1), constant_values=sentinel), span_limit
        )
        value = u[:, :1] + ends
        i, j = divmod(int(value.argmax()), span_limit)
        score = float(value[i, j])
        value[i, j] = sentinel
        if score > best:
            second = max(best, second, float(value.max()))
            best = score
            answer = (rank, offset + i, offset + i + j + 1)
        else:
            second = max(second, score)
    return (*answer, best, float(x[0].sum()), best - max(-1000.0, second))
