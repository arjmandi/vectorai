"""Static book proposals and same-candidate comparisons of spectral features."""

from dataclasses import dataclass

import numpy as np

from .acquire_service import prepare, signals
from .book_heat import Heat
from .connections import Dictionary
from .fragments import windows
from .guide_rank import standard
from .shelf import Lexicon, Text
from .static_tables import similarity

TABLES = ("sse", "shimmer", "mrl", "potion")
BLOCKS = ("static", "feedback", "first", "rotation", "heat", "short")


def take(x, ids):
    return x[np.arange(len(ids))[:, None], ids]


def ranked(x):
    return np.argsort(-x, axis=1, kind="stable")


def columns(table, ids):
    out = []
    for v in table:
        score = standard(v)
        raw = take(v, ids)
        scaled = take(score, ids)
        r = np.array([np.searchsorted(np.sort(-x), -a) for x, a in zip(v, raw, strict=True)])
        out.extend([raw, scaled, scaled - score.max(1, keepdims=True), r])
    return np.stack(out, -1).astype("f")


def dictionary_topics(index, questions, lex, ids, model):
    score = sum(standard(lex[p]) for p in ("tfidf", "bm", "characters"))
    order = ranked(score)[:, :32]
    stack = []
    for i, query in enumerate(questions):
        row = [score[i], lex["characters"][i], lex["bm"][i], lex["tfidf"][i]]
        stack.append(index.inputs(query, order[i], row))
    x = np.concatenate([val for _, val in stack])
    logits = model.predict(x, prediction_type="RawFormulaVal", thread_count=1)
    ptr = np.r_[0, np.cumsum([len(x) for _, x in stack])]
    apart = []
    for i, (active, terms) in enumerate(stack):
        a, _, _ = index.assign(active, logits[ptr[i] : ptr[i + 1]], terms)
        apart.append(a[ids[i]])
    return np.asarray(apart, dtype="f")


def groups(pr, bank, raw, q, parts, pieces):
    # The source matrix has one row per non-overlapping group of words.
    # Question subexpressions may overlap. All maxima use source boundaries.
    whole = np.maximum.reduceat(q @ bank.T, pr[:-1], axis=1)
    m = np.maximum.reduceat(pieces @ bank.T, pr[:-1], axis=1)
    a = pieces @ raw.T
    result = [whole]
    for v in (m, a):
        z = np.add.reduceat(v, parts[:-1], axis=0) / np.diff(parts)[:, None]
        high = np.maximum.reduceat(v, parts[:-1], axis=0)
        low = np.minimum.reduceat(v, parts[:-1], axis=0)
        result.extend([z, high, low])
    return result


@dataclass
class Listing:
    ids: np.ndarray
    raw: dict
    controls: dict

    def features(self, keys):
        return np.concatenate([self.raw[k] for k in keys], axis=-1).astype("f")


class StaticBook:
    def __init__(self, x, tables, blocks=BLOCKS):
        self.text = Text(x["docs"], x["offsets"])
        self.signals = Lexicon(self.text.docs)
        self.bank = {k: tables[k].encode(self.text.docs) for k in TABLES}
        if "feedback" in blocks:
            self.local = Dictionary.build(self.text.docs)
        if {"first", "rotation", "heat"}.intersection(blocks):
            self.heat = Heat.from_rows(self.bank["sse"])
        if "short" in blocks:
            self.ptr, _, segments = windows(self.text.docs)
            self.pieces = tables["sse"].encode(segments)
        self.blocks = blocks

    def request(self, questions, tables, models, record=False):
        if not len(questions):
            raise ValueError("Empty queue")
        lex = signals(self.text, self.signals, questions)
        x, _, base = prepare(self.text, lex, questions, models["lex"])
        input_ = {k: tables[k].encode(questions, True) for k in TABLES}
        direct = {k: similarity(input_[k], self.bank[k]) for k in TABLES}
        inputs = dict(lex=base, bm=lex["bm"], **direct)
        # One answer-independent proposal set shared across all corrections.
        # Ties in an input signal share a rank, including zero lexical overlap.
        mixture = np.zeros_like(base, "d")
        for key in ("lex", *TABLES):
            v = inputs[key]
            order = np.array([np.searchsorted(np.sort(-z), -z) for z in v])
            mixture += (3.0 if key == "lex" else 1.0) / (24.0 + order)
        ids = ranked(mixture)[:, :512].astype("i")
        if ids.shape[1] != 512:
            raise ValueError("This protocol needs 512 passages")
        raw = {
            "static": np.concatenate(
                [take(x, ids), columns([base, mixture, *direct.values()], ids)], -1
            )
        }
        control = {}
        if record:
            control = {k: ranked(v)[:, :512].astype("i") for k, v in inputs.items()}
            control["mixture"] = ids
        if "feedback" in self.blocks:
            raw["feedback"] = dictionary_topics(self.local, questions, lex, ids, models["feedback"])
        if any(k in self.blocks for k in ("first", "rotation", "heat")):
            group = self.heat.score_fast(self.bank["sse"], input_["sse"])
            # The references share the same eigenbasis and transformed question.
            sets = {
                "first": ["step"],
                "rotation": [k for k in group if k.startswith(("drop", "inverse"))],
                "heat": [k for k in group if k.startswith("heat")],
            }
            for key, order in sets.items():
                if key in self.blocks:
                    raw[key] = columns([group[name] for name in order], ids)
                    if record:
                        control.update(
                            {name: ranked(group[name])[:, :512].astype("i") for name in order}
                        )
        if "short" in self.blocks:
            parts, _, pieces = windows(questions, query=True)
            small = groups(
                self.ptr,
                self.pieces,
                self.bank["sse"],
                input_["sse"],
                parts,
                tables["sse"].encode(pieces, True),
            )
            raw["short"] = columns(small, ids)
            if record:
                control.update(
                    {f"short{k}": ranked(v)[:, :512].astype("i") for k, v in enumerate(small)}
                )
        for key in self.blocks:
            if not np.isfinite(raw[key]).all() or abs(raw[key]).max() > 65504:
                raise ArithmeticError(f"Unrepresentable data in {key}")
            raw[key] = raw[key].astype("f2")
        return Listing(ids, raw, control)
