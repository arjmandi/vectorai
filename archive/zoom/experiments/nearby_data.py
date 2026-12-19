"""Reconstruct the initial token views. Only the two training-side functions use grades."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from src.beacon import locate, require, visible_only
from src.beacon_panel import development
from src.data import CACHE, squad
from src.nearby import Streams, selected

from .common import score

BANK = CACHE / "aperture"


def shrink(tokens, ptr, rows):
    lengths = np.diff(ptr)[rows]
    p = np.r_[0, np.cumsum(lengths)]
    idx = np.arange(p[-1]) + np.repeat(ptr[rows] - p[:-1], lengths)
    return tokens[idx], p


def saved(panel, rows, ids, y):
    with np.load(BANK / f"{panel}_query.npz") as q:
        tokens, p = shrink(q["ids"], q["ptr"], rows)
    with np.load(BANK / f"{panel}_doc.npz") as d:
        return Streams(tokens, p, d["ids"], d["ptr"], ids).verify(y, d["slots"])


def subset(panel, y):
    require(panel in ("tune", "check", "test", "adv"), "Unknown observations")
    with np.load(CACHE / "checks" / f"{panel}-input.npz") as t:
        require(all(np.array_equal(v, t[k]) for k, v in y.items()), "Changed input")
        return saved(panel, t["rows"], t["ids"], y)


@dataclass
class Training:
    y: dict
    streams: Streams
    source: np.ndarray
    shortfall: np.ndarray
    paid_rows: np.ndarray
    paid: np.ndarray
    gain: np.ndarray
    digest: str


def training():
    y0, paid, quality, truth, _ = development("tune")
    with np.load(CACHE / "checks" / "tune-input.npz") as f:
        rows = f["rows"]
        old = f["ids"]
    with np.load(BANK / "tune_main_anchors.npz") as f:
        head, ids = f["raw"], f["ids"]
    with np.load(CACHE / "tune-rank.npz") as f:
        prior = f["b"][:, :8]
        require(np.array_equal(ids, f["prior"][:, :8]), "Changed retrieval")
    with np.load(BANK / "tune_query.npz") as q, np.load(BANK / "tune_doc.npz") as d:
        stream = Streams(q["ids"], q["ptr"], d["ids"], d["ptr"], ids)
        slots = d["slots"]
    first = stream.dp[ids] + head[:, :, 0].astype(int)
    last = stream.dp[ids] + head[:, :, 1].astype(int) - 1
    y = visible_only(
        dict(
            prior=prior,
            head=head,
            question=np.diff(stream.qp),
            lead=stream.question[stream.qp[:-1]],
            initial=stream.document[first],
            last=stream.document[last],
            lengths=np.diff(stream.dp)[ids],
            starts=slots[first, 0],
            ends=slots[last, 1],
        )
    )
    stream.verify(y, slots)
    require(
        len(rows) == len(set(rows)) == 3072
        and np.array_equal(old, ids[rows])
        and all(np.array_equal(y[k][rows], y0[k]) for k in y0),
        "Tuning features disagree",
    )
    paper = squad("tune")
    n = len(ids)
    require(n == 9792 and len(paper.queries) == n, "Changed training set")
    source = ids == paper.labels[:, None]
    pointer = locate(y)
    i = np.arange(n)
    quote = []
    for r, j in enumerate(pointer):
        a, b = y["starts"][r, j], y["ends"][r, j]
        text = paper.docs[ids[r, j]][a:b]
        require(len(text) == b - a and text.strip() == text, "No cheap quotation")
        quote.append(score(text, paper.refs[r])[1])
    q = np.asarray(quote, "f").astype(float)
    require(
        np.array_equal(truth, source[rows])
        and np.array_equal(q[rows], quality[i[: len(rows)], pointer[rows], 0]),
        "Changed cheap label",
    )
    gain = np.maximum(quality[i[: len(rows)], pointer[rows], 1] - q[rows], 0.0)
    h = sha256()
    for t in (
        stream.question,
        stream.qp,
        stream.document,
        stream.dp,
        ids,
        source,
        q,
        rows,
        gain,
        paid,
        *y.values(),
    ):
        h.update(np.ascontiguousarray(t))
    return Training(y, stream, source, 1 - q, rows, paid, gain, h.hexdigest())


def design_set():
    y, paid, quality, truth, article = development("check")
    stream = subset("check", y)
    i = np.arange(len(truth))
    ix = locate(y)
    quote = quality[i, ix, 0]
    gain = np.maximum(quality[i, ix, 1] - quote, 0.0)
    return Training(y, stream, truth.astype(bool), 1 - quote, i, paid, gain, ""), article


def narrow(d):
    u = d.paid_rows
    y = selected(d.y, u)
    tokens, p = shrink(d.streams.question, d.streams.qp, u)
    s = Streams(tokens, p, d.streams.document, d.streams.dp, d.streams.addresses[u]).verify(y)
    return Training(y, s, d.source[u], d.shortfall[u], np.arange(len(u)), d.paid, d.gain, d.digest)


def file_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    d = training()
    print(len(d.shortfall), len(d.gain), len(narrow(d).source), d.digest)
