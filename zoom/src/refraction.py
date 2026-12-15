"""Document encoder, graph expansion, whole-view prediction and exact low-cost path search."""

import numpy as np
from catboost import CatBoostRegressor

from .data import OUT
from .discourse import Discourse, geometry
from .folding import History, incidence
from .outlines import Outline
from .views import connect, fill, order


def expand(base, f, pred):
    # The *same* graph, made by the model without transport, for every equilibrium ablation.
    first, mid, last = map(list, base.vertices)
    lens = f["lens"]
    ids = np.arange(len(lens))
    for j in [0, 1, 2]:
        for idx in order(pred[:, j])[: (4 if j == 0 else 2)]:
            if lens[idx] <= 48 and (idx,) not in first:
                first.append((int(idx),))
    strength = pred[:, 1]
    core = order(strength)
    closeness = np.abs(ids - core[0])
    broad = order(strength - 0.06 * np.minimum(closeness, 8))
    # Fill around high-value medium contributions and complete the longest
    # view with statements from the end or the opening of the paper.
    long = order(pred[:, 2])
    mids = {s for s in mid}
    original_length = len(mid)
    for begin in [(), *first]:
        for seq in [core, broad, long]:
            second = fill(lens, begin, seq, 112)
            if second and second not in mids:
                mids.add(second)
                mid.append(second)
    # Guarantee any new first sentence has a legal continuation, even on an
    # unusually short or repetitive input.
    for begin in first:
        if not any(set(begin).issubset(s) for s in mid):
            mid.append(begin)
    for i, second in enumerate([*mid, ()]):
        for budget in [157, 203, 224] if i >= original_length else [183, 224]:
            last.append(fill(lens, second, long, budget))
    return connect([first, mid, last])


def extrema(rows, x, count, op):
    # Empty displays only occur when no sentence fits a legal opening budget.
    buf = np.full((len(count), x.shape[1]), -np.inf if op is np.maximum else np.inf, "f")
    op.at(buf, rows, x)
    buf[count == 0] = 0.0
    return buf


def context_features(states, f, geo, pred, j):
    n = len(pred)
    a = incidence(states, n).astype("f")
    size = np.diff(a.indptr)
    which = np.repeat(np.arange(len(size)), size)
    col = a.indices
    dense = geo["dense"][:, [0, 2, 4, 8, 16, 18, 20, 22, 26]]
    v = np.column_stack(
        [
            pred,
            pred * (f["lens"][:, None] + 5.0) ** 0.78,
            dense,
            f["layout"][:, [0, 1, 2, 10, 11, 12, 13, 15]],
            f["markers"],
        ]
    )
    v = v.astype("f")
    mean = (a @ v) / np.maximum(1, size[:, None])
    high = extrema(which, v[col], size, np.maximum)
    low = extrema(which, v[col, :6], size, np.minimum)
    # Position-specific opening, argument, evidence and conclusion cues.
    nums = np.zeros((len(size), 2), int)
    ok = size != 0
    nums[ok, 0] = col[a.indptr[:-1][ok]]
    nums[ok, 1] = col[a.indptr[1:][ok] - 1]
    boundary = v[nums, :9].reshape(len(size), 18) * ok[:, None]
    lens = f["lens"]
    length = a @ lens
    weighted = a @ v[:, :6]
    estimate = weighted[:, 3:6] / (np.array([21.0, 108.0, 170.0]) + length[:, None])
    best = order(pred[:, j])[:8]
    coverage = a[:, best].toarray()
    if n < 8:
        coverage = np.pad(coverage, ((0, 0), (0, 8 - n)))
    # Average within-display cosine and coverage of the remaining manuscript.
    sim = geo["sim"]
    simtotal = a @ sim
    sum_pairs = simtotal[which, col] - 1
    together = np.bincount(which, sum_pairs, minlength=len(size)) / np.maximum(size * (size - 1), 1)
    simtotal /= np.maximum(1, size[:, None])
    coherence = np.column_stack(
        [together, simtotal.mean(1), simtotal.std(1), simtotal.max(1), simtotal.min(1)]
    )
    remaining = np.column_stack([size, length, nums, nums / n, nums[:, 1] - nums[:, 0]])
    return np.column_stack(
        [mean, high, low, boundary, weighted, estimate, coverage, coherence, remaining]
    ).astype("f")


def forecasts(x, prior):
    older, newer, direct = prior
    base = 0.45 * older + 0.55 * newer
    orders = [order(order(v)) for v in [base, older, newer]]
    return np.column_stack(
        [x, older, newer, base, direct, older - newer, base - base.max(), *orders]
    ).astype("f")


def interpolate(pred, baseline, take, weight=(1, 1, 1), scale=0.0):
    # The blend weight may vary with resolution. Center only by a within-level constant.
    z = []
    for a, b, frac, w in zip(pred, baseline, take, weight, strict=True):
        t = frac * a + (1.0 - frac) * b
        z.append(w * (t - t.mean()) * max(t.std(), 1e-6) ** (-scale))
    return z


def stack(x):
    return [0.45 * old + 0.55 * new for old, new, _ in x]


class Writer:
    def __init__(self, ready=True):
        self.selector = Outline()
        self.head = Discourse()
        if ready:
            self.rank = {
                k: [
                    CatBoostRegressor().load_model(str(OUT / f"article-{k}-{j}.cbm"))
                    for j in range(3)
                ]
                for k in ["local", "field"]
            }

    def prepare(self, sentences, title, embedding):
        prior, f, _ = self.selector.compile(sentences, title)
        geo = geometry(f, embedding)
        local = self.head.predict(geo, "local")
        g = expand(prior, f, local)
        current = self.selector.estimate(g, f)
        before, direct = self.selector.original(g, f)
        base = list(zip(before, current, direct, strict=True))
        return g, f, geo, base, prior

    def matrices(self, g, f, geo, base, mode):
        pred = self.head.predict(geo, mode)
        return [
            forecasts(context_features(s, f, geo, pred, j), base[j])
            for j, s in enumerate(g.vertices)
        ]

    def quality(self, g, f, geo, base, mode):
        matrices = self.matrices(g, f, geo, base, mode)
        models = self.rank["local" if mode == "local" else "field"]
        return [m.predict(x, thread_count=1) for m, x in zip(models, matrices, strict=True)]


def fold(g, lens, scores, cap=224, allowance=0.009, block=32):
    """Pre-screen states by their best possible completion. Preserve canonical indices."""
    if block < 1 or allowance < 0 or not np.isfinite(allowance):
        raise ValueError("Invalid tiling or forecast allowance")
    scores = [np.asarray(x, dtype="d") for x in scores]
    chosen = g.choose(scores)
    if sum(lens[i] for i in g.vertices[-1][chosen[-1]]) <= cap:
        # A nested path needs only its final words. This supplies a valid lower bound.
        upper = sum(float(x.max()) for x in scores)
        lower = sum(float(x[i]) for x, i in zip(scores, chosen, strict=True))
        slack = upper - lower + allowance
        scale = sum(float(np.abs(x).max()) for x in scores)
        tol = 64 * np.finfo(float).eps * max(1.0, scale, abs(allowance))
        ids = [np.flatnonzero(x.max() - np.asarray(x, dtype="d") <= slack + tol) for x in scores]
        vertices = [[s[i] for i in row] for s, row in zip(g.vertices, ids, strict=True)]
        reduced = [x[row] for x, row in zip(scores, ids, strict=True)]
        solution = fold_blocks(vertices, lens, reduced, cap, allowance, block)
        return tuple(int(k[i]) for k, i in zip(ids, solution, strict=True))
    return fold_blocks(g.vertices, lens, scores, cap, allowance, block)


def fold_blocks(vertices, lens, scores, cap=224, allowance=0.009, block=32):
    """Bound the peak memory of the exact union budget calculation.

    Pass one maximizes predicted utility over all feasible blocks.
    Pass two uses the same global threshold for each block and minimizes hidden words.
    """
    if block < 1 or allowance < 0 or not np.isfinite(allowance):
        raise ValueError("Invalid tiling or forecast allowance")
    a, b, c = vertices
    size = min(block, max(1, 4_000_000 // (len(a) * len(c))))

    def pieces():
        for i in range(0, len(b), size):
            h = History([a, b[i : i + size], c], lens)
            v = h.utility([scores[0], scores[1][i : i + size], scores[2]])
            yield i, h, v

    best = max(v.max(where=h.unique <= cap, initial=-np.inf) for _, h, v in pieces())
    if not np.isfinite(best):
        raise ValueError("No feasible view within the total exposure budget")
    chosen = None
    for i, h, v in pieces():
        valid = (h.unique <= cap) & (v >= best - allowance)
        if not valid.any():
            continue
        minimum = h.hidden.min(where=valid, initial=np.iinfo("i4").max)
        valid &= h.hidden == minimum
        val = np.where(valid, v, -np.inf)
        first, middle, last = np.unravel_index(val.argmax(), val.shape)
        item = (int(minimum), -float(val.max()), (int(first), int(i + middle), int(last)))
        if chosen is None or item < chosen:
            chosen = item
    return chosen[2]
