"""Portable document writer and live reader. The write and read paths are separable."""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import orjson
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix

from .data import OUT
from .flow import penalty
from .index import BM, Pages, features, pack, sorted_prior, terms, top, unpack
from .read import END, NULL, SCORE, START, SpanReader
from .refusal import Selective


def serialize(docs, enc, destination, kind="hybrid", *, codes=None):
    if not docs or not all(isinstance(s, str) and s.strip() for s in docs):
        raise ValueError("Enter at least one non-empty string per source paragraph.")
    if kind not in ["hybrid", "bm"]:
        raise ValueError(kind)
    contents = Pages(docs)
    boundaries = np.cumsum([0] + [len(p) for p in contents.pages])
    bm = BM(docs)
    data = dict(
        format=np.int32(1),
        slab=np.frombuffer(b"".join(contents.pages), np.uint8),
        bounds=boundaries,
        vocabulary=np.frombuffer(orjson.dumps(list(bm.vocab)), np.uint8),
        length=bm.length,
        val=bm.matrix.data,
        ptr=bm.matrix.indptr,
        col=bm.matrix.indices,
    )
    if kind == "hybrid":
        if codes is not None and (
            codes.ndim != 2 or len(codes) != len(docs) or not codes.shape[1] or codes.dtype != "u1"
        ):
            raise ValueError("Invalid packed passage vectors")
        data["codes"] = pack(enc.embed(docs, batch=16)) if codes is None else codes
    with (
        nullcontext(destination) if hasattr(destination, "write") else Path(destination).open("wb")
    ) as f:
        np.savez_compressed(f, **data)


def restore(path):
    with np.load(path, allow_pickle=False) as archive:
        if archive["format"].item() != 1:
            raise ValueError("Unexpected index format")
        slab = archive["slab"].tobytes()
        bounds = archive["bounds"]
        contents = Pages([])
        contents.pages = [slab[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
        bm = BM.__new__(BM)
        bm.vocab = {w: i for i, w in enumerate(orjson.loads(archive["vocabulary"].tobytes()))}
        bm.length = archive["length"]
        bm.matrix = csr_matrix(
            (archive["val"], archive["col"], archive["ptr"]), shape=(len(bm.vocab), len(bm.length))
        )
        dense = unpack(archive["codes"]) if "codes" in archive else None
        return contents, bm, dense


@dataclass(frozen=True)
class Read:
    answer: str
    evidence: str
    passage: int
    start: int
    end: int
    reads: int
    chosen_rank: int
    tokens: int
    upper_gap: float | None
    verifier_margin: float | None
    answer_score: float | None
    abstained: bool = False


class Reader:
    def __init__(self, path, enc=None, span=None):
        self.pages, self.bm, self.dense = restore(path)
        if self.dense is not None:
            if enc is None:
                from .net import Net

                enc = Net("bge")
            self.enc = enc
            self.forest = CatBoostClassifier().load_model(str(OUT / "prior.cbm"))
        self.span = span if span is not None else SpanReader()
        self.params = orjson.loads((OUT / "bounded.json").read_bytes())
        self.calibration = orjson.loads((OUT / "cutoffs.json").read_bytes())

    def shortlist(self, questions):
        lexical = (
            self.bm.single(questions[0])[None] if len(questions) == 1 else self.bm.score(questions)
        )
        if self.dense is None:
            ids = top(lexical, 8)
            return ids, -1.5 * np.log(1 + np.arange(ids.shape[1]))[None, :].repeat(len(ids), axis=0)
        q = self.enc.embed(questions, query=True, batch=64)
        ids, x = features(
            q @ self.dense.T, lexical, self.bm.length, np.array([len(terms(t)) for t in questions])
        )
        order, p = sorted_prior(self.forest, x)
        return np.take_along_axis(ids, order[:, :8], axis=1), p[:, :8]

    def read(
        self,
        requests,
        method="balanced",
        schedule=(1, 2, 3, 4, 5, 6, 7, 8),
        batch=16,
        minimum_score=None,
    ):
        if not requests:
            return []
        if batch < 1:
            raise ValueError("Batch size must be positive")
        if minimum_score is not None and not np.isfinite(minimum_score):
            raise ValueError("Minimum score must be finite")
        if self.dense is None and not method.startswith("fixed"):
            raise ValueError("Lexical reader supports fixed depths.")
        if not all(isinstance(t, str) and t.strip() for t in requests):
            raise ValueError("Need a question.")
        ids, b = self.shortlist(requests)
        if method.startswith("risk-"):
            key = method.removeprefix("risk-")
            cfg = orjson.loads((OUT / "selective.json").read_bytes())[key]
            return self.select(
                requests, ids, b, Selective(**cfg["model"]), cfg["threshold"], batch, minimum_score
            )
        m, k = ids.shape
        stop = np.zeros(m, int)
        best = np.full(m, -np.inf)
        win = np.zeros(m, int)
        obs = np.zeros((m, k, 8), "f")
        if method in {"balanced", "fast", "quality"}:
            cfg = dict(
                kind="two",
                scale=1.5,
                center={"fast": 12.0, "balanced": 14.0, "quality": 16.0}[method],
                null=0.5,
                limit=1e6,
            )
        elif method in {"protect", "calibrated"}:
            cfg = dict(kind="threshold", cutoff=self.calibration[method])
        elif method.startswith("fixed"):
            cfg = dict(kind="direct", maxdepth=int(method.removeprefix("fixed")))
        elif method.startswith("all-"):
            key = method.removeprefix("all-")
            if key == "balanced":
                cfg = dict(kind="two", scale=1.5, center=14.0, null=0.5, limit=1e6)
            else:
                cfg = self.params[key]
            if cfg["kind"] != "two":
                raise ValueError(method)
            schedule = (8,)
        else:
            cfg = self.params[method]
        kind = cfg["kind"]
        maxdepth = min(k, cfg.get("maxdepth", 8))
        if maxdepth < 1:
            raise ValueError("Read depth must be positive")
        if kind == "direct":
            schedule = (maxdepth,)
        if kind == "gap":
            schedule = (1, maxdepth) if maxdepth > 1 else (1,)
        if kind == "dual":
            schedule = range(1, maxdepth + 1)
        if (
            not schedule
            or list(schedule) != sorted(set(schedule))
            or schedule[0] < 1
            or schedule[-1] < maxdepth
        ):
            raise ValueError("Schedule must reach the requested depth")
        active = np.arange(m)
        lo = 0
        for hi in schedule:
            hi = min(hi, maxdepth)
            if hi <= lo or not len(active):
                break
            pairs = [(requests[i], self.pages[j]) for i in active for j in ids[i, lo:hi]]
            a = self.span(pairs, batch).reshape(len(active), hi - lo, -1)
            obs[active, lo:hi] = a
            raw = a[:, :, SCORE] - 0.5 * a[:, :, NULL]
            if kind == "two":
                change = penalty(a, cfg["scale"], cfg["center"], cfg["null"])
                local = b[active, lo:hi] + np.maximum(-cfg["limit"], change)
            elif self.dense is None:
                local = raw + b[active, lo:hi]
            else:
                local = b[active, lo:hi] + 1.5 * raw
            w = local.argmax(1)
            values = local[np.arange(len(active)), w]
            improved = values > best[active]
            win[active[improved]] = lo + w[improved]
            best[active] = np.maximum(best[active], values)
            stop[active] = hi
            if hi == maxdepth:
                break
            if kind == "two":
                done = best[active] >= b[active, hi]
            elif kind == "threshold":
                done = best[active] - b[active, hi] > cfg["cutoff"]
            elif kind in ["dual", "gap"]:
                done = b[active, 0] - b[active, 1] >= cfg["gap"]
                if kind == "dual":
                    done |= raw.max(1) >= cfg["conf"]
            else:
                raise ValueError("Unknown policy")
            lo = hi
            active = active[~done]
        out = []
        for i, j in enumerate(win):
            row = obs[i, j]
            pid = int(ids[i, j])
            text = self.pages[pid]
            a, b1 = int(row[START]), int(row[END])
            margin = float(best[i] - b[i, stop[i]]) if kind == "two" and stop[i] < k else None
            score = float(row[SCORE] - 0.5 * row[NULL])
            declined = minimum_score is not None and score < minimum_score
            if declined:
                a, b1 = 0, 0
            out.append(
                Read(
                    text[a:b1],
                    text,
                    pid,
                    a,
                    b1,
                    int(stop[i]),
                    int(j + 1),
                    int(obs[i, :, 6].sum()),
                    margin,
                    float(row[SCORE] - row[NULL]),
                    score,
                    declined,
                )
            )
        return out

    def select(self, requests, ids, prior, model, threshold, batch=16, minimum_score=None):
        """Read a definite prefix in a batch. No passage is opened on a zero-read rejection."""
        m, k = ids.shape
        upper = model.ceiling(prior)
        if (
            upper.shape != (m, k)
            or (np.diff(upper, axis=1) > 0).any()
            or not np.isfinite(upper).all()
            or not np.isfinite(threshold)
            or k < 1
        ):
            raise ValueError("Invalid acceptance model")
        score = np.full(m, threshold, dtype="d")
        count = np.zeros(m, int)
        tokens = np.zeros(m, int)
        winner = np.full(m, -1, int)
        record = np.zeros((m, 8), "f")
        for j in range(k):
            active = np.flatnonzero(upper[:, j] > score)
            if not len(active):
                break
            pairs = [(requests[i], self.pages[ids[i, j]]) for i in active]
            v = self.span(pairs, batch)
            correction = model.cost(v)
            if not np.isfinite(correction).all() or (correction > 0).any():
                raise ValueError("Unexpected verifier output")
            count[active] += 1
            tokens[active] += v[:, 6].astype(int)
            current = upper[active, j] + correction
            better = current > score[active]
            changed = active[better]
            score[changed] = current[better]
            winner[changed] = j
            record[changed] = v[better]
        rows = []
        for i, j in enumerate(winner):
            gap = float(score[i] - upper[i, count[i]]) if count[i] < k else None
            if j < 0:
                rows.append(
                    Read("", "", -1, 0, 0, int(count[i]), 0, int(tokens[i]), gap, None, None, True)
                )
                continue
            pid = int(ids[i, j])
            v = record[i]
            text = self.pages[pid]
            a, b = int(v[START]), int(v[END])
            raw = float(v[SCORE] - 0.5 * v[NULL])
            declined = minimum_score is not None and raw < minimum_score
            if declined:
                a, b = 0, 0
            rows.append(
                Read(
                    text[a:b],
                    text,
                    pid,
                    a,
                    b,
                    int(count[i]),
                    int(j + 1),
                    int(tokens[i]),
                    gap,
                    float(v[SCORE] - v[NULL]),
                    raw,
                    declined,
                )
            )
        return rows
