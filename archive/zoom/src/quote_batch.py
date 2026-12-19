"""Pack consecutive questions and their chosen paragraphs. Read only the chosen locations."""

from dataclasses import dataclass
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from .beacon import require
from .conduit import DIM
from .native import extension


def positions(ptr, rows):
    n = ptr[rows + 1] - ptr[rows]
    require(n.size > 0 and n.min() > 0 and n.max() <= 512, "Empty or long sequence")
    left = np.arange(int(n.max()))
    valid = left < n[:, None]
    return (ptr[rows, None] + np.where(valid, left, 0)).astype("i"), valid


@dataclass
class Source:
    query: np.ndarray
    word: np.ndarray
    qp: np.ndarray
    ref: np.ndarray
    docs: np.ndarray
    ids: np.ndarray
    dp: np.ndarray
    term: np.ndarray
    gate: np.ndarray

    def check(self):
        require(
            self.qp[0] == self.dp[0] == 0
            and self.qp[-1] == len(self.word)
            and self.dp[-1] == len(self.ids)
            and self.query.shape == (len(self.word), 384)
            and self.docs.shape == (len(self.ids), 160)
            and self.term.shape == (len(self.word), 64)
            and self.gate.shape == (len(self.word),)
            and self.ref.shape == (len(self.qp) - 1, 384)
            and (np.diff(self.qp) > 0).all()
            and (np.diff(self.dp) > 0).all()
            and len(self.ids) < 2**31
            and len(self.word) < 2**31
            and self.docs.dtype == np.float16
            and self.query.dtype == np.float16
            and self.gate.dtype == self.term.dtype == np.float32,
            "Unknown bank",
        )
        return self

    @classmethod
    def from_memory(cls, state, tokens):
        w = state.words
        return cls(
            state.query,
            w.question,
            w.qp,
            state.reference,
            np.concatenate([state.code, state.terms.astype("f2")], axis=1),
            w.document,
            w.dp,
            tokens.q,
            tokens.g,
        ).check()


class Batch:
    def __init__(self, source):
        s = source.check()
        self.qp = s.qp
        self.dp = s.dp
        self.xy = tuple(
            mx.array(z)
            for z in (s.query, s.word.astype("i"), s.ref, s.docs, s.ids.astype("i"), s.term, s.gate)
        )
        mx.eval(*self.xy)

    def inputs(self, rows):
        i, j = rows.T
        qpos, a = positions(self.qp, i)
        dpos, b = positions(self.dp, j)
        qpos, dpos = mx.array(qpos), mx.array(dpos)
        q, w, r, d, t, y, z = self.xy
        return (
            q[qpos],
            w[qpos],
            mx.array(a),
            r[mx.array(i.astype("i"))],
            d[dpos],
            t[dpos],
            mx.array(b),
            y[qpos],
            z[qpos],
        )

    def read(self, net, rows, block=64, full=True, inspect=None):
        require(
            rows.ndim == 2
            and rows.shape[1] == 2
            and rows.dtype.kind in "iu"
            and rows.min() >= 0
            and rows[:, 0].max() + 1 < len(self.qp)
            and rows[:, 1].max() + 1 < len(self.dp)
            and block > 0,
            "Invalid address",
        )
        fn = extension("quote_stats").stats
        start = clock()
        lengths = np.diff(self.dp)[rows[:, 1]].astype("i")
        order = np.argsort(lengths, kind="stable")
        packet = np.empty((len(rows), 6), float)
        features = np.empty((len(rows), DIM if full else 0), "f")
        padded = 0
        infer = decode = 0.0
        for k in range(0, len(order), block):
            b = order[k : k + block]
            t = clock()
            pred = net(*self.inputs(rows[b])).astype(mx.float16)
            raw = np.asarray(pred)
            a = clock()
            padded += raw.shape[0] * raw.shape[1]
            score, extra = fn(raw.astype("f"), lengths[b], 30, full)
            packet[b] = score
            features[b] = extra
            infer += a - t
            decode += clock() - a
            if inspect is not None:
                inspect(b, raw, score, extra)
        require(
            np.isfinite(packet).all()
            and np.isfinite(features).all()
            and (packet[:, 1] <= lengths).all()
            and (packet[:, 0] < packet[:, 1]).all()
            and (packet[:, 1] - packet[:, 0] <= 30).all(),
            "Malformed proposal",
        )
        return (
            packet,
            features,
            dict(
                pairs=len(rows),
                tokens=int(lengths.sum()),
                padded=padded,
                forward=infer,
                decode=decode,
                total=clock() - start,
            ),
        )
