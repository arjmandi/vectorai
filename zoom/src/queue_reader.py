"""Read a queue at a hard token cap. Source coordinates survive window extraction."""

from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import aperture
from .action_cost import BASE, indicators
from .allowance import OPTIONS, choose, gains, units
from .index import pack
from .lens import Reply, answer, complete
from .library import serialize
from .native import extension
from .windows import Windows


class PairProjection:
    """Expose the regular document projection and keep the secondary projection from the same pass."""

    def __init__(self, base, extra):
        self.base, self.extra = base, extra
        self.chunks = []

    def document(self, x):
        u, y = self.base.document(x), self.extra.document(x)
        mx.eval(u, y)
        self.chunks.append(np.array(y))
        return u

    def save(self, file, bank):
        length = bank.length
        order = np.argsort(length, kind="stable")
        count = 0
        code = np.empty((len(bank.token), 96), "f2")
        for chunk in self.chunks:
            for i, j in enumerate(order[count : count + len(chunk)]):
                code[bank.ptr[j] : bank.ptr[j + 1]] = chunk[i, 1 : length[j] + 1]
            count += len(chunk)
        assert count == len(length) and np.isfinite(code).all()
        scale = np.maximum(0.0001, abs(code).max(axis=1, keepdims=True)).astype("f") / 127
        values = np.round(code / scale).clip(-127, 127).astype("i1")
        np.savez(file, code=values, scale=scale.astype("f2"))
        self.chunks.clear()


def write_pair(path, encoder, head, second, docs):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    pair = PairProjection(head, second)
    bank = aperture.encode(encoder, pair, docs, "doc", batch=24)
    serialize(docs, None, path / "index.vzm", codes=pack(bank.pooled))
    aperture.save(bank, path / "tokens.npz", 8)
    pair.save(path / "extra.npz", bank)
    return sum((path / a).stat().st_size for a in ("index.vzm", "tokens.npz", "extra.npz"))


def load_extra(path, bank):
    with np.load(Path(path) / "extra.npz") as f:
        h = mx.array(f["code"]).astype(mx.float16) * mx.array(f["scale"])
        mx.eval(h)
    if h.shape != bank.code.shape:
        raise ValueError("Second projection has wrong shape")
    return replace(bank, code=h)


def width_input(q, doc, rank, mode, log):
    if mode == "full":
        return complete(q, doc, None, rank)
    size = int(mode.removeprefix("w"))
    if size not in (64, 96, 128):
        raise ValueError("Unsupported width")
    size = min(size, len(doc), 381 - len(q))
    if size == len(doc):
        return complete(q, doc, None, rank)
    start = extension("short_window").start(log, size)
    if start < 0:
        start = Windows.posterior(log, temp=1.7).best(size, 10, 1.0).start
    ids, ty, [(a, b, _, _)] = complete(q, doc[start : start + size], None, rank)
    return ids, ty, [(a, b, rank, start)]


def confidence_plan(cost, conf, cap, option, by_cost=False):
    rank = -conf / cost[:, option] if by_cost else -conf
    remaining = cap * len(cost)
    ids = np.zeros(len(cost), int)
    for i in np.argsort(-rank, kind="stable"):
        if cost[i, option] <= remaining:
            ids[i] = option
            remaining -= cost[i, option]
    return ids


def process(reader, requests, config, model=None, second=None, bank=None, batch=32, tick=None):
    def stage(key):
        if tick is not None:
            tick(key)

    n = len(requests)
    q, idx, p = reader.retrieve(requests, True)
    stage("retrieve")
    x, logs = aperture.predict(reader.head, q, reader.docs, idx, full=True)
    add = None
    if second is not None:
        add, _ = aperture.predict(second, q, bank, idx)
    stage("pointer")
    z, fees, pointer, conf, order, b = indicators(p, x, q.length, reader.docs.length[idx], add)
    cost = units(fees)
    cap = config["cap"]
    if "option" in config:
        decision = confidence_plan(cost, conf, cap, config["option"], config.get("ratio", False))
    else:
        reward = gains(model.predict(z, fees), config["weight"])
        decision = choose(reward, cost, cap * n, config["mode"]).actions
    pay = cost[np.arange(n), decision]
    if pay.sum() > cap * n:
        raise ArithmeticError("Budget overrun")
    stage("decision")
    depth = np.zeros(n, int)
    work, owner, bill = [], [], np.zeros(n, int)
    for i, t in enumerate(decision):
        if t == 0:
            continue
        width, name = BASE[OPTIONS[t]]
        k = int(name[-1])
        depth[i] = k
        for j in order[i, :k]:
            qd = width_input(q.ids(i), reader.docs.ids(idx[i, j]), j, width, logs[i * 8 + j])
            bill[i] += len(qd[0])
            work.append(qd)
            owner.append(i)
    assert np.array_equal(pay, bill) and len(work) == depth.sum()
    stage("packing")
    raw = answer(reader.model, work, batch)
    stage("reader")
    answer_idx = np.zeros((n, 3), int)
    answer_idx[:, 0] = pointer
    answer_idx[:, 1:] = x[np.arange(n), pointer, :2].astype(int)
    if work:
        prior = p + 2 * x[:, :, 2]
        score = prior[owner, raw[:, 0].astype(int)] + 1.5 * (
            raw[:, 3].astype("d") - 0.5 * raw[:, 4]
        )
        first = np.r_[0, np.cumsum(depth)]
        for i in np.flatnonzero(depth):
            start = first[i]
            k = start + np.argmax(score[start : first[i + 1]])
            assert owner[k] == i
            answer_idx[i] = raw[k, :3].astype(int)
    results = []
    for i, (j, start, end) in enumerate(answer_idx):
        doc = int(idx[i, j])
        a, c = reader.docs.coordinates(doc, start, end)
        page = reader.pages[doc]
        while a < c and page[a].isspace():
            a += 1
        while c > a and page[c - 1].isspace():
            c -= 1
        results.append(
            Reply(
                page[a:c],
                doc,
                a,
                c,
                int(depth[i]),
                int(bill[i]),
                "reader" if depth[i] else "pointer",
                int(j + 1),
            )
        )
    lengths = np.sort([len(z[0]) for z in work])
    padded = sum(
        ((int(t[-1]) + 7) // 8) * 8 * len(t)
        for i in range(0, len(lengths), batch)
        if len(t := lengths[i : i + batch])
    )
    stage("format")
    return results, padded
