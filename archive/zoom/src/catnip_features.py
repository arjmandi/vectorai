"""Features of one unmarked question and source. No access to other requests."""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .azalea_scope import Guard, marker
from .bluebell import CONTENT, terms
from .data import CACHE
from .guten import check
from .thistle import Page

HOME = CACHE / "catnip"
SEED = 871002
FOLDS = 5
FAMILY = (
    "not no never cannot neither nowhere nobody nothing none nor hardly without rarely scarcely barely seldom unless unlike".split(),
    "few little least only except excepting instead despite missing restricted opposite strictly lack less unable lacking before until".split(),
    "failed fail fails failure impossible prevent decline reject refusal refuse prohibit oppose absence against absent rather contrary deny avoid unable prohibit incorrect".split(),
    "but however yet despite though although instead while unless until if except because nonetheless even".split(),
    "might may would should could must will can shall had have has was be are were is did does do".split(),
)
NEG_AFFIX = re.compile(r"^(?:un|non|im|in|il|ir|dis|anti|mis|de)[a-z]{3,}|less(?:ly)?$")
FEATURES = (
    "all",
    "change",
    "text",
    "average",
    "cue",
    "overlap",
    "distinct",
    "ratio",
    "unique",
    "length",
    "early",
    "late",
    "contrast",
    "prob_count",
    "prob_ratio",
)
DIMS = len(FEATURES)


def checksum(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        t = np.ascontiguousarray(x)
        h.update(f"{t.dtype.str}:{t.shape}:".encode())
        h.update(memoryview(t).cast("B"))
    return h.hexdigest()


def page(item):
    words = tuple(item.passage.split())
    guard = Guard.make(words)
    bounds = guard.bounds.tolist()
    parts = tuple(words[a:b] for a, b in zip(bounds, bounds[1:], strict=False))
    return Page(words, parts, (), ()), guard


def trigrams(content):
    return {t[i : i + 3] for t in content for i in range(len(t) - 2)}


def describe(item):
    """The first ten columns are reused by the path scorer."""
    shelf, guard = page(item)
    q = terms(item.question)
    c = trigrams(q)
    lines = [" ".join(part) for part in shelf.units]
    tokens = [terms(t) for t in lines]
    freq = Counter(w for row in tokens for w in row)
    n = len(lines)
    results = []
    for i, (text, row) in enumerate(zip(lines, tokens, strict=True)):
        overlap = q & row
        m = len(shelf.units[i])
        unit = CONTENT.findall(text.casefold())
        cue = sum(marker(w) for w in shelf.units[i])
        check(bool(cue) == bool(guard.blocked[i]))
        punct = [
            text.count(w) for w in (",", ".", "!", "?", "-", "—", ";", ":", "(", "'", '"', "’")
        ]
        contains = [sum(t in a for t in unit) for a in FAMILY]
        strength = sum(1 + 12 // freq[w] for w in overlap)
        unique = sum(freq[w] == 1 for w in overlap)
        char = len(c & trigrams(row))
        neg_count = sum(bool(NEG_AFFIX.search(t)) for t in unit)
        memo = [
            m,
            int(cue > 0),
            len(overlap),
            strength,
            unique,
            i,
            n - 1 - i,
            contains[3],
            n,
            len(q),
            m / len(shelf.words),
            i / max(n - 1, 1),
            len(text) / m,
            cue,
            int(guard.blocked.sum()),
            len(set(unit)),
            len(row),
            len(unit),
            sum(t.isdigit() for t in unit),
            sum(w.istitle() for w in shelf.units[i]),
            sum(w.isupper() for w in shelf.units[i]),
            sum(len(t) > 9 for t in unit),
            char,
            char / max(1, len(c)),
            len(overlap) / max(len(row), 1),
            len(overlap) / max(len(q), 1),
            len(overlap) / m,
            strength / m,
            neg_count,
            neg_count / m,
            bool(i and guard.blocked[i - 1]),
            bool(i + 1 < n and guard.blocked[i + 1]),
            sum(freq[w] == 1 for w in row),
            sum(1 / freq[w] for w in row),
            *(v / m for v in contains),
            *contains,
            *punct,
        ]
        results.append(memo)
    return shelf, lines, np.asarray(results, dtype="d")


def design(features, forecast):
    """Bounded signals. Add features over the displayed sentence set."""
    x = features
    m, cut, share, weight, unique, start, end, counter, n, query = x[:, :10].T
    p = forecast.mean(1)
    z = np.column_stack(
        [
            forecast,
            p,
            cut,
            np.minimum(1, share / 5),
            np.minimum(1, weight / 55),
            share / np.maximum(query, 1),
            np.minimum(1, unique / 4),
            m / 48,
            1 / (start + 1),
            1 / (end + 1),
            np.minimum(counter, 1),
            p / np.maximum(1, m / 18),
            p * (1 + share / np.maximum(query, 1)) / 2,
        ]
    )
    check(z.shape == (len(features), DIMS) and np.isfinite(z).all())
    return z


@dataclass
class Store:
    pages: list
    lines: list
    ptr: np.ndarray
    x: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        parts = [describe(r) for r in rows]
        return cls(
            [a[0] for a in parts],
            [t for a in parts for t in a[1]],
            np.cumsum([0] + [len(a[1]) for a in parts]),
            np.vstack([a[2] for a in parts]),
        )

    def location(self, i):
        return slice(self.ptr[i], self.ptr[i + 1])

    def signature(self):
        h = hashlib.sha256()
        for t in self.lines:
            b = t.encode()
            h.update(len(b).to_bytes(4, "big"))
            h.update(b)
        return checksum(self.ptr, self.x), h.hexdigest()


def make_fold(ids):
    names = list(dict.fromkeys(ids))
    check(len(names) >= FOLDS)
    rank = np.random.default_rng(SEED).permutation(len(names)) % FOLDS
    fold = dict(zip(names, rank, strict=True))
    return np.array([fold[v] for v in ids])


def supervised(store, raw):
    from .lilac import structure
    from .lilac_grade import normalized
    from .thistle import witness

    edge = np.full(len(store.x), -1, "i")
    y = np.zeros((len(edge), 2), "i")
    target = []
    members = []
    for mapping in structure(raw).values():
        ix = [mapping[k] for k in range(4)]
        check(len(ix) == len(mapping) == 4)
        pairs, options = witness([store.pages[i] for i in ix])
        truth = [normalized(raw[i]["label"]) for i in ix]
        goal = sum(1 << j for j, (a, b) in enumerate(pairs) if truth[a] != truth[b])
        for i, v in zip(ix, options, strict=True):
            loc = store.location(i)
            bits = np.array([b for n, b in v])
            check(np.all(edge[loc] == -1))
            edge[loc] = bits
            y[loc] = np.column_stack([bits > 0, (bits & goal) > 0])
        target.append(goal)
        members.append(ix)
    check(np.all(edge >= 0) and np.all(y[:, 1] <= y[:, 0]))
    return edge, np.array(members, dtype="i"), np.array(target, dtype="i"), y


class Learner:
    def __init__(self, x, lines, labels):
        import lightgbm as lgb
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        from .caraway_rank import params

        models = [
            lgb.train(params(), lgb.Dataset(x, label=truth), num_boost_round=100)
            for truth in labels.T
        ]
        self.boost = models
        # Identical surfaces receive the sum of their multiplicities for each class.
        counts = Counter(zip(lines, labels[:, 0], strict=True))
        items = list(counts)
        self.word = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=24000, sublinear_tf=True
        )
        self.letter = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=40000, sublinear_tf=True
        )
        t = [line for line, k in items]
        vec = hstack([m.fit_transform(t) for m in (self.word, self.letter)], format="csr")
        self.logistic = LogisticRegression(C=4.0, solver="lbfgs", tol=1e-8, max_iter=400)
        self.logistic.fit(
            vec, np.asarray([k for line, k in items]), sample_weight=np.array(list(counts.values()))
        )
        check(self.logistic.n_iter_.max() < 400)

    def predict(self, x, lines):
        from scipy.sparse import hstack

        items = list(dict.fromkeys(lines))
        vec = hstack([m.transform(items) for m in (self.word, self.letter)], format="csr")
        raw = self.logistic.predict_proba(vec)[:, 1]
        scores = dict(zip(items, raw, strict=True))
        result = np.column_stack(
            [*(m.predict(x, num_threads=1) for m in self.boost), [scores[k] for k in lines]]
        )
        check(result.shape == (len(x), 3) and np.all((result >= 0) & (result <= 1)))
        return result

    def summary(self):
        return dict(
            dim_word=len(self.word.vocabulary_),
            dim_letters=len(self.letter.vocabulary_),
            steps=int(self.logistic.n_iter_.max()),
            coef=checksum(self.logistic.coef_, self.logistic.intercept_),
            **{
                f"tree_{i}": hashlib.sha256(m.model_to_string().encode()).hexdigest()
                for i, m in enumerate(self.boost)
            },
        )
