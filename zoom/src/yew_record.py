"""Verify local paid replies. No hidden teacher columns are added to the open information."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .beacon import FIELDS, observation
from .maple_data import Memory
from .pine import visible
from .pine_data import receipt
from .rowan import check
from .rowan_data import digest
from .yew import HOME, METHODS, SPLITS, Work, convert, price


def fingerprint(strings):
    h = sha256()
    for s in strings:
        row = s.encode("utf-8")
        h.update(len(row).to_bytes(8, "little"))
        h.update(row)
    return h.hexdigest()


@dataclass
class Reply:
    answer: np.ndarray
    raw: np.ndarray
    paid: np.ndarray
    active: np.ndarray
    ptr: np.ndarray
    points: np.ndarray

    def logits(self, ix, mask, valid):
        left = self.ptr[ix]
        check(np.array_equal(mask.sum(1) + 1, np.diff(self.ptr)[ix]) and not (mask & ~valid).any())
        pos = left[:, None] + np.cumsum(mask, axis=1)
        return self.points[left], np.where(mask[:, :, None], self.points[pos], 0.0)


@dataclass
class Open:
    work: Work
    prior: dict
    ids: np.ndarray
    span: np.ndarray
    pred: np.ndarray
    ptr: np.ndarray
    bag: np.ndarray
    features: np.ndarray
    ref: np.ndarray

    def inputs(self, ix):
        valid = visible(self.work.d[ix])
        at = self.ptr[ix, None] + np.where(valid, np.arange(valid.shape[1]), 0)
        return self.pred[at] * valid[:, :, None], valid


def available(key, docs, asks):
    check(key in (*SPLITS, "pilot"))
    (log,) = receipt("yew_" + key + "_inputs")
    path = HOME / key / "input.npz"
    check(
        log["question_hash"] == fingerprint(asks)
        and log["doc_hash"] == fingerprint(docs)
        and log["sha256"] == digest(path)
    )
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    y = observation({k: data[k] for k in FIELDS})
    ids = data["ids"]
    check(
        ids.shape == (len(asks), 8)
        and ids.dtype.kind in "iu"
        and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        and len(data["page_ptr"]) == len(docs) + 1
    )
    bank = Memory(
        data["code"],
        data["tokens"],
        data["qp"],
        data["q"].astype("f2"),
        data["g"].astype("f2"),
        data["doc_code"],
        data["page_token"],
        data["page_ptr"],
    )
    i, j = np.indices(ids.shape).reshape(2, -1)
    w = Work.make(bank, ids, i, j)
    check(
        np.array_equal(y["question"], np.diff(bank.qp))
        and np.array_equal(y["lengths"], np.diff(bank.dp)[ids])
        and np.array_equal(np.diff(data["ptr"]), w.d)
        and data["ptr"][0] == 0
        and data["pred"].shape == (w.d.sum(), 5)
        and np.isfinite(data["pred"]).all()
    )
    return Open(
        w,
        y,
        ids,
        data["page_span"],
        data["pred"],
        data["ptr"],
        data["bag"],
        data["features"],
        data["ref"],
    )


def reply(stage, key, state, docs):
    check(stage in (*SPLITS, "pilot") and 0 <= key < len(METHODS))
    row = receipt("yew_" + stage + "_readers")[key]
    method, rate = METHODS[key]
    file = HOME / stage / f"read{key}.npz"
    check(row["method"] == method and float(row["rate"]) == rate and digest(file) == row["sha256"])
    with np.load(file) as f:
        answer, raw, paid, active, points = [
            f[k] for k in ("answer", "raw", "cost", "active", "points")
        ]
    w = state.work
    w.audit(paid, method, rate)
    check(
        all(int(row[k]) == v for k, v in price(paid).items())
        and np.array_equal(raw, convert(w, answer, state.span, docs))
    )
    early, last = np.unpackbits(active, axis=2, bitorder="little").astype(bool).transpose(1, 0, 2)
    check(
        not (last & ~early).any()
        and not (early & (np.arange(384) >= w.d[:, None])).any()
        and np.array_equal(early.sum(1) + w.q + 3, paid[:, 0])
        and np.array_equal(last.sum(1) + w.q + 3, paid[:, 1])
    )
    ptr = np.r_[0, np.cumsum(last.sum(1) + 1)]
    check(
        points.shape == (ptr[-1], 2)
        and np.isfinite(points).all()
        and np.array_equal(points[ptr[:-1]].sum(1), answer[:, 4])
    )
    out = Reply(answer, raw, paid, last, ptr, points)
    for ix in w.chunks(128):
        p = w.packet(ix)
        live = visible(p.length)
        selected = last[ix, : live.shape[1]]
        cls, y = out.logits(ix, selected, live)
        full = np.zeros((*p.ids.shape, 2), "f")
        mask = np.zeros_like(p.ids, bool)
        full[p.doc] = y[live]
        full[:, 0] = cls
        mask[p.doc] = selected[live]
        check(np.array_equal(p.choose(full, mask, w.rank[ix]), answer[ix]))
    return out
