"""Triple, ordered-pair, positive request and abstention scores for a frozen release."""

import numpy as np

from .edge_data import codes, pairs
from .edge_decide import matches, ratio, score
from .edge_law import DEGREE, reverse_order

HEAD = {"P17", "P131", "P27", "P150", "P175", "P577", "P463", "P527", "P495", "P361"}


def addresses(x, width):
    keys = np.asarray(x, dtype=np.int64)
    if keys.ndim != 1 or (np.diff(keys) <= 0).any() or (keys < 0).any() or (keys >= width).any():
        raise ValueError("Check sorted unique addresses")
    return keys


def harmonic(a, b):
    return ratio(2 * a * b, a + b)


def resolution(guess, truth, seen):
    hits = matches(guess, truth)
    ok = guess[hits]
    seen_ok = int(matches(ok, seen).sum())
    raw = score(len(guess), len(truth), len(ok))
    adjusted = (len(ok) - seen_ok) / (len(guess) - seen_ok + 1e-5)
    wrong = guess[~hits]
    switched = int(np.isin(wrong // DEGREE, truth // DEGREE).sum())
    return ok, dict(
        **raw,
        seen=seen_ok,
        ign=harmonic(adjusted, raw["recall"]),
        right_pair_wrong_property=switched,
        wrong_property_fraction=ratio(switched, len(wrong)),
    )


class Inventory:
    def __init__(self, sizes, truth, seen=(), allowed=None, frequent=None):
        self.sizes = tuple(sizes)
        self.n = len(sizes)
        self.ptr = np.r_[0, np.cumsum([n * (n - 1) for n in self.sizes], dtype=np.int64)]
        self.width = int(self.ptr[-1]) * DEGREE
        self.entities = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
        self.head = np.concatenate(
            [pairs(n)[0] + a for a, n in zip(self.entities[:-1], sizes, strict=True)]
        )
        self.lookup = np.repeat(np.arange(len(sizes)), np.diff(self.ptr))
        props = np.arange(DEGREE) if allowed is None else addresses(allowed, DEGREE)
        self.m = len(props)
        self.valid = np.isin(np.arange(DEGREE), props)
        if frequent is None:
            frequent = np.asarray([k for k, code in enumerate(codes()) if code in HEAD])
        self.rare = ~np.isin(np.arange(DEGREE), frequent)
        self.truth = self.filter(truth)
        self.seen = self.filter(seen)
        if not matches(self.truth, self.seen).sum() == len(self.seen):
            raise ValueError("Seen claims should be correct")
        self.long_tail = self.truth[self.rare[self.truth % DEGREE]]
        self.requests = self.freq(self.truth)
        self.positive = len(self.requests)
        self.slots = int(self.entities[-1]) * self.m
        self.empty = self.slots - self.positive
        self.per_doc = self.counts(self.truth)
        self.titles = len(sizes)

    def filter(self, x):
        full = addresses(x, self.width)
        return full[self.valid[full % DEGREE]]

    def freq(self, guess):
        row, code = divmod(guess, DEGREE)
        keys = self.head[row] * DEGREE + code
        return np.unique_counts(keys).values

    def tally(self, guess):
        row, code = divmod(guess, DEGREE)
        keys = self.head[row] * DEGREE + code
        return np.bincount(keys, minlength=int(self.entities[-1]) * DEGREE)

    def counts(self, idx):
        return np.bincount(self.lookup[idx // DEGREE], minlength=self.n)

    def evaluate(self, x):
        guess = self.filter(x)
        ok, metrics = resolution(guess, self.truth, self.seen)
        other = guess[self.rare[guess % DEGREE]]
        tail = score(len(other), len(self.long_tail), int(matches(other, self.long_tail).sum()))
        metrics.update({"tail_" + k: v for k, v in tail.items()})
        gold, chosen, right = map(self.tally, (self.truth, guess, ok))
        missed = int(((gold == 0) & (chosen > 0)).sum())
        strict = (chosen == right) & (right == gold)
        exact = int(((gold > 0) & strict).sum())
        multiple = int((gold > 1).sum())
        all_values = int(((gold > 1) & strict).sum())
        metrics.update(
            requests=self.slots,
            positive=self.positive,
            exact=exact,
            positive_exact=ratio(exact, self.positive),
            hit=int((right > 0).sum()),
            nonempty_hit=ratio(int((right > 0).sum()), self.positive),
            multiple=multiple,
            complete_multi=all_values,
            multi_exact=ratio(all_values, multiple),
            empty=self.empty,
            false=missed,
            false_per_1000=1000 * ratio(missed, self.empty),
            meansize=ratio(len(guess), self.slots),
            answered=int((chosen > 0).sum()),
            claims_per_reply=ratio(len(guess), int((chosen > 0).sum())),
        )
        documents = np.column_stack((self.counts(guess), self.per_doc, self.counts(ok)))
        return metrics, documents

    def reverse(self):
        return np.concatenate(
            [reverse_order(n) + a for n, a in zip(self.sizes, self.ptr[:-1], strict=True)]
        )


def breaches(x, reverse, law):
    """Count all transitive consequences that are demanded by each positive source."""
    rate = active = bad = 0
    row, role = divmod(x, DEGREE)
    for code, targets in law.mapping:
        idx = row[role == code]
        for target in targets:
            if target == code:
                continue
            need = (idx if target < DEGREE else reverse[idx]) * DEGREE + target % DEGREE
            rate += len(need)
            bad += int((~np.isin(need, x)).sum())
        active += len(idx)
    return dict(obligations=rate, triggers=active, violations=bad, error=ratio(bad, rate))


def point(m):
    given, real, ok = np.moveaxis(m, -1, 0)
    return 2 * ok / np.maximum(1, given + real)


def contrasts(values, names, draws=10000, seed=41368):
    """Resample entire articles once per draw. Paired choices fixed before test."""
    keys = ("main", *(k for k in names if k != "main"))
    if "main" not in names:
        raise ValueError("First key must be the main reader")
    mat = np.stack([values[names[k]] for k in keys], axis=1)
    if not (mat[:, :, 1] == mat[:, :1, 1]).all():
        raise ValueError("Different tasks")
    observed = point(mat.sum(0))
    n = len(mat)
    rng = np.random.default_rng(seed)
    sim = []
    design = mat.reshape(n, -1).astype(float)
    for start in range(0, draws, 250):
        weights = rng.multinomial(n, np.full(n, 1 / n), min(draws - start, 250))
        sim.append(point((weights @ design).reshape(-1, len(keys), 3)))
    simulated = np.vstack(sim)
    rows = []
    for j in range(1, len(keys)):
        diff = simulated[:, 0] - simulated[:, j]
        lo, hi, lower, upper = np.quantile(diff, [0.025, 0.975, 0.0025, 0.9975])
        rows.append(
            dict(
                target=names["main"],
                comparator=keys[j],
                other=names[keys[j]],
                target_f1=observed[0],
                other_f1=observed[j],
                change=observed[0] - observed[j],
                lo=lo,
                hi=hi,
                lower=lower,
                upper=upper,
                draws=draws,
                seed=seed,
            )
        )
    return rows
