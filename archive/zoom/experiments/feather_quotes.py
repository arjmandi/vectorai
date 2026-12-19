"""Freeze unpaid quotations before inspecting any answers from the larger reader or humans."""

import gc
import sys
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np
import torch
from safetensors.torch import load_file

from src.beacon import locate, require, visible_only
from src.beacon_record import PANELS as ORIGINAL
from src.beacon_record import read
from src.data import CACHE, OUT
from src.feather_net import MODES, Reader
from src.gather import Map, normalized, pack
from src.pointer import anchors
from src.velocity_store import check_seals

from .aperture_embed import encode
from .aperture_head import Bank, Pairs
from .beacon_grade import observed, single
from .common import write
from .feather_train import WARM, document, inputs, path
from .literary_bert import Encoder
from .nearby_data import BANK, file_digest
from .nearby_stream import questions, streams
from .question_field import Field
from .reader_replay import records
from .scout_prepare import HOME as SCOUT
from .scout_prepare import intermediate

HOME = CACHE / "feather"
PANELS = dict(tune=9792, check=3072, part1=10000, part2=10000, part3=10000, test=10570, adv=3000)
CONTROL = ("qflow", "qlocal", "qonce", "dflow", "dlocal", "donce")
SWAP = ("equilibrium_step", "step_equilibrium")
BATCH = 64


class Table(Bank):
    def __init__(self, x, tokens, ptr, cls=None):
        require(ptr[-1] == len(x) == len(tokens) and ptr[0] == 0, "Invalid token bank")
        self.data = torch.from_numpy(x)
        self.ptr = ptr
        self.length = np.diff(ptr)
        self.ids = torch.from_numpy(tokens.astype("i"))
        self.ref = torch.from_numpy(cls) if cls is not None else torch.zeros((len(self.length), 1))


class Request(Pairs):
    def __init__(self, q, d):
        self.q, self.d = q, d


@dataclass
class Work:
    panel: str
    features: Pairs
    y: dict
    ids: np.ndarray
    rows: np.ndarray
    ix: np.ndarray
    ptr: np.ndarray
    slots: np.ndarray

    def queries(self, all_sites):
        if all_sites:
            return np.column_stack((np.repeat(self.ix, 8), self.ids.ravel()))
        return np.column_stack((self.ix, self.ids[np.arange(len(self.ids)), locate(self.y)]))

    def verify(self):
        p = self.features
        n = PANELS[self.panel]
        require(
            self.ids.shape == (n, 8)
            and self.rows.shape == self.ix.shape == (n,)
            and len(np.unique(self.rows)) == n,
            "Changed request membership",
        )
        require(
            np.array_equal(self.ptr, p.d.ptr)
            and np.array_equal(self.y["lengths"], p.d.length[self.ids])
            and np.array_equal(self.y["question"], p.q.length[self.ix]),
            "Changed length",
        )
        q, d = p.q, p.d
        require(
            np.array_equal(self.y["lead"], q.ids.numpy()[q.ptr[self.ix]]), "Changed leading token"
        )
        i = p.d.ptr[self.ids]
        a = i + self.y["head"][:, :, 0].astype(int)
        b = i + self.y["head"][:, :, 1].astype(int) - 1
        require(
            np.array_equal(self.slots[a, 0], self.y["starts"])
            and np.array_equal(self.slots[b, 1], self.y["ends"])
            and np.array_equal(d.ids.numpy()[a], self.y["initial"])
            and np.array_equal(d.ids.numpy()[b], self.y["last"]),
            "Changed offsets or document words",
        )
        return self


def untuned(p):
    # The synthesis here uses only the inputs, including the 6,720 extra tuning questions.
    with np.load(BANK / "tune_main_anchors.npz") as f:
        pointers, ids = f["raw"], f["ids"]
    require(np.array_equal(ids, p.ids), "Wrong tuning ranking")
    q, d = p.q, p.d
    first = d.ptr[ids] + pointers[:, :, 0].astype(int)
    last = d.ptr[ids] + pointers[:, :, 1].astype(int) - 1
    return visible_only(
        dict(
            prior=p.prior,
            head=pointers,
            question=q.length,
            lead=q.ids.numpy()[q.ptr[:-1]],
            initial=d.ids.numpy()[first],
            last=d.ids.numpy()[last],
            lengths=d.length[ids],
            starts=d.slots[first, 0],
            ends=d.slots[last, 1],
        )
    )


def archive(panel, p):
    with np.load(CACHE / "checks" / f"{panel}-input.npz") as f:
        rows, ids = f["rows"], f["ids"]
        y = visible_only(f)
    require(
        np.array_equal(p.ids[rows], ids) and np.array_equal(p.prior[rows], y["prior"]),
        "Different archive",
    )
    if panel == "tune":
        y0 = untuned(p)
        require(all(np.array_equal(y0[k][rows], a) for k, a in y.items()), "Different tuning rows")
        rows, ids, y = np.arange(len(p.ids)), p.ids, y0
    return Work(panel, p, y, ids, rows, rows, p.d.ptr, p.d.slots).verify()


def locate_archive(panel):
    if panel in ORIGINAL:
        stamp = single(panel)
        y = observed(panel, stamp)
        index = read(panel, "index", stamp)
        with np.load(CACHE / f"recovery_live_{panel}_index_single" / "tokens.npz") as t:
            return y, index["requests"], index["ids"], t["ptr"], t["spans"]
    # Recover the ungraded fields without loading the bulky tokens' hidden states.
    q, d = {}, {}
    for t, name in ((q, "query"), (d, "doc")):
        with np.load(BANK / f"{panel}_{name}.npz") as f:
            t.update({k: f[k] for k in ("ptr", "ids", "slots")})
    p = Request(*(Table(np.zeros((len(t["ids"]), 1), "f2"), t["ids"], t["ptr"]) for t in (q, d)))
    p.d.slots = d["slots"]
    with np.load(CACHE / f"{panel}-rank.npz") as f:
        p.ids, p.prior = f["prior"][:, :8], f["b"][:, :8]
    a = archive(panel, p)
    return a.y, a.rows, a.ids, a.ptr, a.slots


def attach(p, document_values, query, gate):
    p.d.data = document_values
    p.term = torch.from_numpy(query)
    p.gate = torch.from_numpy(gate)
    require(
        p.d.data.shape == (p.d.ptr[-1], 160)
        and query.shape == (p.q.ptr[-1], 64)
        and gate.shape == (p.q.ptr[-1],),
        "Wrong document projection or question",
    )


@torch.inference_mode()
def prepare(panel, net, requests):
    timings = dict(
        panel=panel,
        n=PANELS[panel],
        docs=0.0,
        queries=0.0,
        projections=0.0,
        saved=0.0,
        question_gap=0.0,
        gate_gap=0.0,
    )
    start = clock()
    if panel not in ORIGINAL:
        p = Pairs(panel)
        w = archive(panel, p)
        t = clock()
        d = document(p.d.data, load_file(str(WARM)))
        q, g = Map().forward(p.q.data.numpy(), True)
        attach(p, d, q, g)
        timings.update(projections=clock() - t)
    else:
        y, rows, ids, ptr, slots = locate_archive(panel)
        s = streams(panel, y, requests)
        require(
            np.array_equal(s.addresses, ids) and np.array_equal(s.dp, ptr), "Wrong token stream"
        )
        t = clock()
        states = encode(net, [requests[panel][r] for r in rows], "query", batch=48)
        require(
            np.array_equal(states["ptr"], s.qp) and np.array_equal(states["ids"], s.question),
            "Wrong question",
        )
        qbank = Table(states["x"], s.question, s.qp, states["cls"])
        q, g = Map().forward(states["x"], True)
        timings["queries"] = clock() - t
        t = clock()
        d = intermediate(net, s.document, s.dp, False)
        timings["docs"] = clock() - t
        p = Request(qbank, Table(d, s.document, s.dp))
        w = Work(panel, p, y, ids, rows, np.arange(len(y["lead"])), ptr, slots).verify()
        t = clock()
        report = next(row for row in records("scout_prepare") if row["panel"] == panel)
        file = SCOUT / f"{panel}.npz"
        require(file_digest(file) == report["sha"], "Wrong word table")
        with np.load(file) as data:
            u, gate = data["q"], data["g"]
            code = data["d"]
        timings["question_gap"] = float(np.abs(u - q).max())
        timings["gate_gap"] = float(np.abs(g - gate).max())
        require(
            np.array_equal(u, q)
            and np.array_equal(g, gate)
            and np.array_equal(code, pack(Map().forward(d))),
            "Projection did not replay",
        )
        with np.load(CACHE / f"recovery_live_{panel}_index_single" / "tokens.npz") as tkn:
            main = tkn["code"].astype("f2") * tkn["scale"]
        tdata = torch.from_numpy(np.concatenate([main, normalized(code).astype("f2")], axis=1))
        timings["saved"] = clock() - t
        # The six control readers still need uncoded documents. Install these after their use.
        p.ports = (tdata, u, gate)
    timings.update(tokens=int(w.ptr[-1]), index_bytes=162 * int(w.ptr[-1]), setup=clock() - start)
    return w, timings


def training_check():
    histories = [records("feather_" + mode) for mode in MODES]
    keys = (
        "epoch",
        "fit",
        "initial",
        "parameters",
        "order",
        "validation_rows",
        "validation",
        "positive",
    )
    require(min(map(len, histories)) == max(map(len, histories)) == 6, "Missing pass")
    for a, b in zip(*histories, strict=True):
        require(all(a[k] == b[k] for k in keys), "Different training data or seed")


def reader(method, smoke):
    if method in CONTROL:
        net = Field(method[1:])
        file = OUT / f"aperture-{method}.safetensors"
    else:
        fitted, _, at_test = method.partition("_")
        net = Reader(at_test or fitted)
        file = path(fitted, smoke)
    net.load_state_dict(load_file(str(file)))
    return net.eval(), file_digest(file)


def valid(head, lengths):
    require(
        head.shape == (*lengths.shape, 6)
        and np.isfinite(head).all()
        and (head[..., 0] >= 0).all()
        and (head[..., 1] > head[..., 0]).all()
        and (head[..., 1] - head[..., 0] <= 30).all()
        and (head[..., 1] <= lengths).all()
        and np.array_equal(head[..., :2], head[..., :2].astype(int)),
        "Invalid quotation",
    )


@torch.inference_mode()
def run(w, method, smoke=False):
    net, seal = reader(method, smoke)
    p = w.features
    full = method in MODES
    rows = w.queries(full)
    if smoke:
        rows = rows[: 64 * (8 if full else 1)]
    lengths = p.d.length[rows[:, 1]]
    order = np.argsort(lengths, kind="stable")
    start = clock()
    work = pairs = invalid = 0
    elapsed = decoded = 0.0
    out = np.empty((len(rows), 6))
    for k in range(0, len(order), BATCH):
        ids = order[k : k + BATCH]
        subset = rows[ids]
        mark = clock()
        args = p.batch(subset) if method in CONTROL else inputs(p, subset)
        raw = net(*args).numpy()
        work += raw.shape[0] * raw.shape[1]
        pairs += raw.shape[0] * raw.shape[1] * args[0].shape[1]
        t = clock()
        elapsed += t - mark
        a, b = raw[:, :, :2].argmax(1).T
        invalid += int(((b < a) | (b >= a + 30)).sum())
        out[ids] = anchors(raw.astype("f2"))
        decoded += clock() - t
        if k and k % (BATCH * 400) == 0:
            print(w.panel, method, k, len(rows), round(clock() - start, 3), flush=True)
    total = clock() - start
    valid(out, lengths)
    report = dict(
        panel=w.panel,
        method=method,
        requests=len(rows) // (8 if full else 1),
        pairs=len(rows),
        tokens=int(lengths.sum()),
        padded=work,
        matches=pairs,
        invalid=invalid,
        forward=elapsed,
        decode=decoded,
        total=total,
        parameters=sum(t.numel() for t in net.parameters()),
        weight=seal,
    )
    print(w.panel, method, len(rows), invalid, round(total, 3), flush=True)
    return (out.reshape(-1, 8, 6) if full else out), report


def persist(w, prep, smoke=False):
    outputs = {}
    times = []
    if w.panel in ORIGINAL:
        for method in CONTROL:
            outputs[method], timing = run(w, method, smoke)
            times.append(timing)
        attach(w.features, *w.features.ports)
        del w.features.ports
        gc.collect()
    else:
        for method in CONTROL:
            with np.load(BANK / f"{w.panel}_{method}_anchors.npz") as f:
                require(np.array_equal(f["ids"][w.rows], w.ids), "Address order changed")
                outputs[method] = f["raw"][w.rows]
                valid(outputs[method], w.y["lengths"])
    for method in (*MODES, *SWAP):
        outputs[method], timing = run(w, method, smoke)
        times.append(timing)
    if smoke:
        return
    file = HOME / f"{w.panel}-unpaid.npz"
    require(not file.exists(), "Preserve prior predictions")
    vectors = dict(rows=w.rows, ids=w.ids, opening=locate(w.y), main=w.y["head"], **outputs)
    tmp = file.with_suffix(".stage")
    with tmp.open("wb") as stream:
        np.savez(stream, **vectors)
    with np.load(tmp) as f:
        require(
            set(f) == set(vectors) and all(np.array_equal(f[k], v) for k, v in vectors.items()),
            "Incomplete predictions",
        )
    tmp.replace(file)
    prep.update(size=file.stat().st_size, sha=file_digest(file))
    return prep, times


def main(args):
    require(not args or args in (["smoke"], ["pilot"]), "Usage: [smoke|pilot]")
    smoke = bool(args)
    check_seals(
        "FEATHER-CODE", "FEATHER-QUOTE-PLAN", "FEATHER-QUOTE-CODE", "GATHER-FIT", "SCOUT-INPUTS"
    )
    torch.set_num_threads(1)
    if not smoke:
        check_seals("FEATHER-FIT")
        training_check()
    HOME.mkdir(exist_ok=True, parents=True)
    alltimes = []
    reports = []
    encoder = requests = None
    for panel in ["check"] if args == ["smoke"] else ["part1"] if args == ["pilot"] else PANELS:
        if panel in ORIGINAL and encoder is None:
            requests = questions()
            encoder = Encoder()
            encoder.model.encoder.layer = encoder.model.encoder.layer[:9]
        w, prep = prepare(panel, encoder, requests)
        print("ready", prep, flush=True)
        a = persist(w, prep, smoke)
        if smoke:
            return
        report, times = a
        reports.append(report)
        alltimes.extend(times)
        del w
        gc.collect()
    write("feather_openings", reports)
    write("feather_compute", alltimes)


if __name__ == "__main__":
    main(sys.argv[1:])
