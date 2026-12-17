"""Reproduce the 3,072 original proposals and measure the two distribution algorithms."""

import gc
from dataclasses import asdict
from time import perf_counter as clock

import mlx.core as mx
import numpy as np
import torch

from src.beacon import require
from src.beacon_record import digest
from src.capacity import Batches, Meter, run
from src.conduit import uncertainty
from src.conduit_input import Quote
from src.conduit_policy import bids
from src.data import CACHE
from src.native import extension
from src.pointer import anchors
from src.quote_batch import Source
from src.velocity_store import check_seals

from .common import write
from .conduit_data import models as forecast
from .conduit_data import observations
from .conduit_read import addresses
from .dividend_estimate import models, setup
from .feather_quotes import BATCH, inputs, prepare
from .junction_read import fitted, verify_work
from .overtake_select import law
from .pledge_service import context
from .reader_replay import records

HOME = CACHE / "fast_quote"
FILE = HOME / "check.npz"
N = 3072
MODES = ("arrays", "enumerate", "moving")


def window(ptr, rows):
    a = ptr[rows]
    b = ptr[rows + 1]
    require((b > a).all(), "Empty passage")
    return np.concatenate([np.arange(i, j) for i, j in zip(a, b, strict=True)]), np.r_[
        0, np.cumsum(b - a)
    ]


def nonempty(source, rows):
    require(
        rows.shape == (N, 2)
        and len(source.qp) == N + 1
        and np.array_equal(rows[:, 0], np.arange(N))
        and np.all(rows[:, 1] >= 0)
        and np.all(rows[:, 1] < len(source.dp) - 1),
        "Incorrect addresses",
    )


def compact(w, rows):
    p = w.features
    questions = rows[:, 0]
    docs, ids = np.unique(rows[:, 1], return_inverse=True)
    q, qp = window(p.q.ptr, questions)
    d, dp = window(p.d.ptr, docs)
    source = Source(
        p.q.data.numpy()[q],
        p.q.ids.numpy()[q],
        qp,
        p.q.ref.numpy()[questions],
        p.d.data.numpy()[d],
        p.d.ids.numpy()[d],
        dp,
        p.term.numpy()[q],
        p.gate.numpy()[q],
    ).check()
    new = np.column_stack([np.arange(len(rows)), ids])
    nonempty(source, new)
    return source, new


def parts(source, rows):
    lengths = np.diff(source.dp)[rows[:, 1]].astype("i")
    order = np.argsort(lengths, kind="stable")
    return [(b, lengths[b]) for b in (order[k : k + BATCH] for k in range(0, len(order), BATCH))]


@torch.inference_mode()
def prepare_data():
    start = clock()
    trained, signature = fitted("exchange")
    w, _ = prepare("check", None, None)
    verify_work(w)
    rows, j = addresses(w)
    old = observations("check", w.y)
    require(np.array_equal(j, old.pointer), "New address")
    source, new = compact(w, rows)
    labels = parts(source, new)
    ready = clock()
    batches = []
    for b, sizes in labels:
        z = trained(*inputs(w.features, rows[b])).numpy().astype("f2")
        require(z.shape == (len(b), sizes.max(), 3), "Padding changed")
        batches.append(z)
    stop = clock()
    print(
        "prepared",
        len(rows),
        sum(len(b) * max(s) for b, s in labels),
        round(stop - start, 3),
        flush=True,
    )
    return (
        source,
        new,
        labels,
        batches,
        old,
        dict(
            n=N,
            docs=len(source.dp) - 1,
            tokens=int(sum(m.sum() for b, m in labels)),
            padded=sum(len(b) * int(max(m)) for b, m in labels),
            setup=ready - start,
            network=stop - ready,
            model=signature,
        ),
    )


def archive(source, new, labels, batches, info):
    HOME.mkdir(exist_ok=True, parents=True)
    path = HOME / "pending.npz"
    with path.open("wb") as stream:
        np.savez(
            stream, **asdict(source), rows=new, **{f"score{k}": b for k, b in enumerate(batches)}
        )
    with np.load(path) as data:
        require(
            all(np.array_equal(data[k], v) for k, v in asdict(source).items())
            and np.array_equal(new, data["rows"])
            and all(np.array_equal(data["score" + str(k)], z) for k, z in enumerate(batches))
            and len(batches) == len(labels),
            "Input lost",
        )
    path.replace(FILE)
    return dict(**info, bytes=FILE.stat().st_size, sha=digest(FILE))


def restore():
    row = records("fast_quote_source")[0]
    require(
        digest(FILE) == row["sha"] and FILE.stat().st_size == int(row["bytes"]), "Missing proposals"
    )
    with np.load(FILE) as h:
        x = Source(**{k: h[k] for k in Source.__annotations__}).check()
        rows = h["rows"]
        nonempty(x, rows)
        labels = parts(x, rows)
        scores = [h[f"score{k}"] for k in range(len(labels))]
    return x, rows, labels, scores


def read(method, labels, scores):
    native = extension("quote_stats").stats
    start = clock()
    packet, extra = np.empty((N, 6)), np.empty((N, 24), "f")
    for (b, sizes), z in zip(labels, scores, strict=True):
        if method == "arrays":
            x = anchors(z)
            y = uncertainty(z, sizes, x)
        else:
            x, y = native(z.astype("f"), sizes, 30, True, method == "enumerate")
        packet[b] = x
        extra[b] = y
    return packet, extra, clock() - start


class Decisions:
    def __init__(self):
        y, self.raw, _, words, self.view = context("check", {})
        self.base = setup("check", words, y, law(), models())
        self.prices = forecast()
        self.old = observations("check", y)
        self.expected, self.reference = self.after(self.old)

    def after(self, proposal):
        j, r, _, _ = bids(self.base, self.view, proposal, self.prices)
        gate = Meter(self.raw)
        answer = run(self.base, gate, j, r["span"], "primary", Batches.make(N), ("protected",))[
            "protected"
        ]
        gate.confirm(answer.act)
        return r["span"], answer

    def assess(self, method, packet, extra):
        new = Quote.load(
            dict(pointer=self.old.pointer, packet=packet, extra=extra), self.base.y["lengths"]
        )
        price, item = self.after(new)
        a, b = self.reference, item
        changed = (new.packet[:, :2] != self.old.packet[:, :2]).any(1)
        both = (a.act.mask == 0) & (b.act.mask == 0)
        code = b.code != a.code
        require(not code[both].any(), "Changed unpaid address")
        p = abs(self.old.packet[:, 2:] - packet[:, 2:])
        drift = abs(self.old.extra - extra)
        return dict(
            method=method,
            n=N,
            intervals=int(changed.sum()),
            packet_error=float(p.max()),
            feature_error=float(drift.max()),
            changed_features=int(np.count_nonzero(drift)),
            price_error=abs(price - self.expected).max(),
            prices=int((price != self.expected).sum()),
            masks=int((b.act.mask != a.act.mask).sum()),
            order=int((b.act.trace != a.act.trace).sum()),
            codes=int(code.sum()),
            both_stopped=int(both.sum()),
            different_span=int((changed & both).sum()),
            returns=int((code | (changed & both)).sum()),
        )


def main():
    mx.set_default_device(mx.cpu)
    torch.set_num_threads(1)
    check_seals("FAST-QUOTE-PLAN", "FAST-QUOTE-CODE", "CONDUIT-READ", "JUNCTION-FIT")
    source, rows, labels, scores, old, info = prepare_data()
    gc.collect()
    seconds = []
    results = {}
    for mode in MODES:
        packet, extra, _ = read(mode, labels, scores)
        require(np.array_equal(packet[:, :2], old.packet[:, :2]), "Different pair")
        if mode == "arrays":
            require(
                np.array_equal(packet, old.packet) and np.array_equal(extra, old.extra),
                "Failed to reproduce archived reader",
            )
        results[mode] = packet, extra
    rng = np.random.default_rng(81037)
    for rep in range(5):
        for slot, mode in enumerate(rng.permutation(MODES)):
            packet, extra, elapsed = read(mode, labels, scores)
            x, y = results[mode]
            require(
                np.array_equal(x, packet) and np.array_equal(y, extra), "Decoding is not repeatable"
            )
            seconds.append(dict(rep=rep + 1, slot=slot + 1, method=mode, n=N, seconds=elapsed))
    row = archive(source, rows, labels, scores, info)
    del scores, source
    gc.collect()
    study = Decisions()
    changes = []
    for method in MODES:
        t = study.assess(method, *results[method])
        elapsed = [v["seconds"] for v in seconds if v["method"] == method]
        changes.append(
            dict(**t, median=np.median(elapsed), minimum=min(elapsed), maximum=max(elapsed))
        )
        print(
            method,
            round(changes[-1]["median"], 5),
            t["feature_error"],
            t["prices"],
            t["returns"],
            flush=True,
        )
    write("fast_quote_source", [row])
    write("fast_quote_time", seconds)
    write("fast_quote_statistics", changes)


if __name__ == "__main__":
    main()
