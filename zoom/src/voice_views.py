"""Price a simultaneous round of candidate insertions and construct a nested view."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .portrait import CAPS, ensure
from .voice_encoder import normalize as length_one
from .voice_menu import DIRECTIONS, normalize, reading
from .voice_transport import balance, columns, estimate, gaps

EPS = 0.25
SHARPNESS = 48.0


def directions(u, p, cost, logits):
    ensure(
        len(u) == len(cost) == len(logits) == p[-1]
        and p[0] == 0
        and (np.diff(p) > 0).all()
        and (cost > 0).all()
    )

    def blend(w):
        return length_one(np.add.reduceat(u * w[:, None], p[:-1], axis=0))

    return dict(
        learned=blend(cost * np.exp(logits)), words=blend(cost), uniform=blend(np.ones(len(u)))
    )


@dataclass
class Material:
    word: object
    dense: np.ndarray
    norm: np.ndarray
    logits: dict


def prepare(items, u, expected):
    ensure(set(expected) == set(DIRECTIONS) and len(items) >= 2 and len(u) == items[-1].hi)
    output = []
    for c in items:
        y = (c.costs**0.75)[:, None] * u[c.lo : c.hi]
        norm = np.einsum("ij,ij->i", y, y)
        projected = {k: SHARPNESS * (y @ q.T) for k, q in expected.items()}
        ensure(
            all(
                v.shape == (len(y), len(items)) and np.isfinite(v).all() for v in projected.values()
            )
        )
        output.append(Material(c, y, norm, projected))
    return output


class State:
    def __init__(self, item, rule, allowed):
        self.item = item
        self.rule = rule
        self.allowed = allowed.copy()
        self.c = c = item.word
        self.y = item.dense
        self.dense = item.logits[rule.direction]
        self.lexical_mass = np.zeros(c.x.shape[1])
        self.lexical_size = 16.0
        self.sentence = np.zeros(self.y.shape[1])
        self.sentence_size = EPS
        self.left = np.zeros(c.numerator.shape[1])
        self.right = np.zeros_like(self.left)
        self.on = np.zeros(len(c.costs), bool)
        self.used = 0

    def offers(self):
        c = self.c
        logits = np.zeros_like(c.numerator)
        if self.rule.share < 1:
            size = self.lexical_size + 2 * (c.x @ self.lexical_mass) + c.norm
            logits += (1 - self.rule.share) * (self.left + c.numerator) / np.sqrt(size[:, None])
        if self.rule.share > 0:
            size = self.sentence_size + 2 * (self.y @ self.sentence) + self.item.norm
            logits += (
                self.rule.share
                * (self.right + self.dense)
                / np.sqrt(np.maximum(EPS, size[:, None]))
            )
        return logits

    def frozen(self):
        c = self.c
        first = c.numerator / np.sqrt(16 + c.norm[:, None])
        second = self.dense / np.sqrt(EPS + self.item.norm[:, None])
        return (1 - self.rule.share) * first + self.rule.share * second

    def add(self, i):
        ensure(self.allowed[i] and not self.on[i])
        self.on[i] = True
        self.used += int(self.c.costs[i])
        if self.rule.share < 1:
            a, b = self.c.x.indptr[i : i + 2]
            self.lexical_mass[self.c.x.indices[a:b]] += self.c.x.data[a:b]
            self.lexical_size = 16.0 + self.lexical_mass @ self.lexical_mass
            self.left += self.c.numerator[i]
        if self.rule.share > 0:
            self.sentence += self.y[i]
            self.sentence_size = EPS + self.sentence @ self.sentence
            self.right += self.dense[i]

    def direct(self):
        u = self.c.verify(self.on)
        y = self.y[self.on].sum(0)
        v = self.dense[self.on].sum(0) / np.sqrt(EPS + y @ y)
        return (1 - self.rule.share) * u + self.rule.share * v


def candidate(state, j, tier, current, p):
    c = state.c
    permitted = state.allowed & ~state.on
    fits = permitted & (c.costs <= CAPS[tier] - state.used)
    if not fits.any():
        return None
    rule = state.rule
    post = state.offers()
    h = post - current
    earlier = reading(c, tier, rule)

    def pick(value):
        if rule.kind == "none":
            merit = earlier
        else:
            merit = earlier + rule.weight * normalize(value / c.density, permitted)
        return int(np.argmax(np.where(fits, merit, -np.inf)))

    other = -1
    if rule.kind == "own":
        row = pick(h[:, j])
    elif rule.kind == "none":
        row = pick(None)
    elif rule.kind == "frozen":
        y = state.frozen()
        row = pick(y[:, j] - y.mean(1))
    else:
        correct, linear = gaps(p, h, j)
        if rule.kind == "slope":
            row = pick(linear)
        else:
            row = pick(correct)
            if rule.kind == "balance":
                other = int(row != pick(linear))
    return row, post[row], other


def write(material, rule, audit=None):
    """Steps in one round share the pre-round priorities. No sequential chapter preference."""
    n = len(material)
    coupled = rule.kind in ("balance", "slope")
    layers = range(2, -1, -1) if rule.order == "backward" else range(3)
    result = [None] * 3
    saved = [np.ones(len(t.word.costs), bool) for t in material]
    logs = []
    for tier in layers:
        start = clock()
        if rule.order != "forward" or tier == 0:
            states = [State(obj, rule, allow) for obj, allow in zip(material, saved, strict=True)]
            z = np.zeros((n, n))
            current = balance(z) if coupled else None
        before = 0 if current is None else current.score
        calls = alters = rounds = negative = positive = uncertain = 0
        iterations = 0
        err = lower = upper = worst = 0.0
        while True:
            if coupled:
                prob = current.prob
            elif rule.kind == "column":
                prob = columns(z)[0]
            else:
                prob = None
            after = z.copy()
            progress = 0
            for j, state in enumerate(states):
                pick = candidate(state, j, tier, z[:, j], None if prob is None else prob[:, j])
                if pick is None:
                    continue
                idx, value, changed = pick
                state.add(idx)
                after[:, j] = value
                progress += 1
                alters += max(0, changed)
            if not progress:
                break
            rounds += 1
            calls += progress
            if coupled:
                h = after - z
                bound = estimate(current, h)
                end = balance(after, current.u)
                gain = end.score - current.score
                lo = bound["lower"]
                hi = bound["upper"]
                err = max(
                    err,
                    lo - (gain + end.bound),
                    gain - current.bound - hi,
                    bound["slope"] - bound["floor"] - bound["width"],
                )
                ensure(err < 1e-7)
                iterations += end.iterations
                worst = max(worst, end.bound)
                lower += lo
                upper += hi
                positive += int(lo >= 0)
                negative += int(hi < 0)
                uncertain += int(lo < 0 <= hi)
                if audit is not None:
                    audit(tier, rounds, z, after, current, end)
                current = end
            z = after
        masks = [s.on.copy() for s in states]
        result[tier] = np.concatenate(masks)
        if rule.order == "backward":
            saved = masks
        direct = np.column_stack([s.direct() for s in states])
        check = float(np.max(abs(direct - z)))
        ensure(check < 2e-8 and all(s.used <= CAPS[tier] for s in states))
        net = current.score - before if coupled else 0
        if coupled:
            ensure(
                positive + negative + uncertain == rounds
                and lower <= net + 1e-6
                and net <= upper + 1e-6
            )
        logs.append(
            dict(
                slot=tier,
                changes=calls,
                rounds=rounds,
                different=alters,
                iterations=iterations,
                positive=positive,
                negative=negative,
                uncertain=uncertain,
                lower=lower,
                upper=upper,
                net=net,
                violation=err,
                duality=worst,
                error=check,
                seconds=clock() - start,
            )
        )
    masks = np.stack(result)
    ensure(rule.restart or (masks[:-1] <= masks[1:]).all())
    return masks, logs
