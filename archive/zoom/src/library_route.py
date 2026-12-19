"""An index of lexical evidence by book. No positional search and no paragraph scores here."""

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

WORD = re.compile(r"\w+", re.UNICODE)


def prefix_free(text):
    """Stress operation. Replace each capitalized token except a short list of question openers."""
    common = {
        "what",
        "which",
        "where",
        "when",
        "why",
        "how",
        "who",
        "whom",
        "whose",
        "in",
        "the",
        "a",
        "is",
        "to",
        "are",
        "do",
        "did",
        "does",
        "according",
        "can",
        "after",
        "at",
        "if",
        "as",
        "from",
        "on",
        "by",
    }

    def filter_word(m):
        u = m[0]
        if u[:1].isupper() and (m.start() > 0 or u.lower() not in common):
            return "someone"
        return u

    return WORD.sub(filter_word, text)


@dataclass
class Titles:
    words: dict
    count: np.ndarray
    capitals: np.ndarray
    seen: np.ndarray
    size: np.ndarray

    @classmethod
    def from_text(cls, stream):
        lexicon = {"": 0}
        tables = []
        for docs in stream:
            doc = Counter()
            tokens = Counter()
            high = Counter()
            for s in docs:
                row = WORD.findall(s)
                lower = [t.casefold() for t in row]
                doc.update(set(lower))
                tokens.update(lower)
                high.update(t.casefold() for t in row if t[0].isupper())
            for key in tokens:
                lexicon.setdefault(key, len(lexicon))
            if not tokens:
                raise ValueError("Empty book")
            tables.append((tokens, high, doc))
        if not len(tables):
            raise ValueError("No books")
        b = np.zeros((3, len(lexicon), len(tables)), "i")
        for i, col in enumerate(tables):
            for m, table in enumerate(col):
                if not table:
                    continue
                b[m, [lexicon[t] for t in table], i] = list(table.values())
        return cls(lexicon, *b, b[0].sum(0))

    def save(self, path):
        import orjson
        import zstandard as zstd

        # Destination indices are the order of tokens in the vocabulary.
        packed = orjson.dumps(list(self.words))
        with path.open("wb") as file:
            np.savez(
                file,
                names=np.frombuffer(zstd.ZstdCompressor(level=3).compress(packed), "u1"),
                count=self.count,
                cap=self.capitals,
                seen=self.seen,
            )

    @classmethod
    def load(cls, path):
        import orjson
        import zstandard as zstd

        with np.load(path) as a:
            terms = orjson.loads(zstd.ZstdDecompressor().decompress(a["names"].tobytes()))
            raw = a["count"]
            if len(terms) != len(raw):
                raise ValueError("Damaged lexical index")
            return cls({t: i for i, t in enumerate(terms)}, raw, a["cap"], a["seen"], raw.sum(0))

    def fields(self, questions):
        if not len(questions):
            raise ValueError("No requests")
        words = []
        cap = []
        ptr = [0]
        k = len(self.size)
        for q in questions:
            row = WORD.findall(q)
            if not row:
                row = [""]
            unique = {}
            for t in row:
                key = self.words.get(t.casefold(), 0)
                unique[key] = unique.get(key, False) or t[:1].isupper()
            words.extend(unique)
            cap.extend(unique.values())
            ptr.append(len(words))
        flag = np.array(cap)[:, None]
        length = self.size[None, :]
        seen = self.seen[words].astype("d")
        count = self.count[words].astype("d")
        capitals = self.capitals[words].astype("d")
        known = count > 0
        docs = known.sum(1, keepdims=True)
        rarity = np.log((k + 0.5) / (docs + 0.5))
        all_ = count.sum(1, keepdims=True)
        proportion = (all_ + 0.1) / (length.sum() + 0.1)
        baseline = proportion * length
        share = np.where(known, count / np.maximum(all_, 1.0), 0.0)
        centered = np.log((count + 1.0) / (baseline + 1.0))
        common = count * 1.0e5 / (length + 1.0)
        capital_share = capitals / (capitals.sum(1, keepdims=True) + 0.1)
        strength = share * rarity
        ptr = np.array(ptr[:-1])
        sequence = [
            known,
            known * rarity,
            share,
            share**2,
            share * flag,
            strength,
            flag * strength,
            centered,
            centered * flag,
            np.maximum(centered, 0),
            np.log1p(seen) * rarity,
            np.log1p(seen) * flag * rarity,
            np.log1p(common),
            np.log1p(common) * rarity,
            capital_share * flag,
            np.log1p(capitals) * rarity,
            known * (docs == 1),
            known * (docs == 1) * flag,
            count / (count + baseline + 1.0),
            np.log((count + 1000 * proportion) / (length + 1000) / proportion),
            np.log((count + 50000 * proportion) / (length + 50000) / proportion),
        ]
        sums = [np.add.reduceat(x, ptr) for x in sequence]
        largest = [
            np.maximum.reduceat(x, ptr)
            for x in (
                share,
                share * flag,
                strength,
                centered,
                flag * centered,
                np.log1p(seen) * rarity,
                np.log1p(capitals) * rarity,
            )
        ]
        items = sums + largest + [np.broadcast_to(np.log(length), sums[0].shape)]
        h = np.stack(items, 2)
        return h - h.mean(1, keepdims=True)


def posterior(score, steps=0):
    """Log-likelihood evidence as a continuous replicator trajectory from a uniform prior."""
    x = np.asarray(score, "d")
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or type(steps) is not int or steps < 0:
        raise ValueError("Check title scores")
    if not steps:
        return softmax(x, axis=1)
    distance = x - x.max(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(distance > -steps, steps * np.log1p(distance / steps), -np.inf)
    return softmax(z, axis=1)


def quantity(questions):
    """Features of the request that might distinguish a single fact from a chain."""
    flags = "and or who what how when which where why whom whose did was does is are were would could has do have between after before the on relationship to as in during while by regarding if then according that both first subsequent later finally ultimately compare change development impact".split()
    out = []
    for q in questions:
        row = WORD.findall(q)
        words = [t.casefold() for t in row]
        counts = Counter(words)
        cap = [t for t in row[1:] if t[0].isupper()]
        places = [i for i, t in enumerate(words) if t == "and"]
        desc = [
            1,
            len(row),
            len(counts),
            len(cap),
            len(set(cap)),
            sum(t.isdigit() for t in row),
            len(q),
            q.count(","),
            q.count("'"),
            q.count('"'),
            q.count("?"),
            max(places, default=-1) + 1,
            len(q.split(",")[-1]),
            sum(t.endswith("ing") for t in words),
        ]
        desc.extend(counts[t] for t in flags)
        desc.extend(float(t == words[0]) if row else 0 for t in flags[:18])
        out.append(desc)
    if not out:
        raise ValueError("No requests")
    return np.array(out, "d")


@dataclass
class Gate:
    coef: np.ndarray
    shape: np.ndarray
    offset: np.ndarray
    scale: np.ndarray
    rate: float = 1.0

    @classmethod
    def load(cls, path):
        with np.load(path) as a:
            return cls(**dict(a))

    def save(self, path):
        np.savez(path, **self.__dict__)

    def predict(self, book, questions, steps=0):
        raw = book.fields(questions) @ self.coef
        a = posterior(raw * self.rate, steps)
        q = quantity(questions)
        logits = ((q - self.offset) / self.scale) @ self.shape
        b = posterior(logits, steps)
        return a, b
