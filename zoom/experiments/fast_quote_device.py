"""Replay the same quotations, then propagate every numerical change through the one-read queue."""

import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np
import torch

from src.beacon import require
from src.beacon_record import digest
from src.conduit_input import Quote
from src.data import CACHE
from src.fast_quote import Model, path
from src.feather import solve
from src.native import extension
from src.quote_batch import Batch
from src.quote_certificate import diagnostic, parallel
from src.velocity_store import check_seals

from .common import write
from .fast_quote_data import Decisions, N, restore
from .feather_quotes import BATCH, Request, Table, inputs
from .junction_read import fitted
from .reader_replay import records

MODES = ("torch", "float_host", "float_metal", "half_host", "half_metal")


def linear(solver):
    def call(m, c, u):
        return np.asarray(path(*(mx.array(x) for x in (m, c, u)), solver))

    return call


def prepared(x):
    p = Request(Table(x.query, x.word, x.qp, x.ref), Table(x.docs, x.ids, x.dp))
    p.term = torch.from_numpy(x.term)
    p.gate = torch.from_numpy(x.gate)
    return p


@torch.inference_mode()
def old(net, p, rows, labels, inspect):
    fn = extension("quote_stats").stats
    start = clock()
    packet, features = np.empty((N, 6)), np.empty((N, 24), "f")
    infer = decode = 0.0
    for b, sizes in labels:
        first = clock()
        z = net(*inputs(p, rows[b])).numpy().astype("f2")
        middle = clock()
        a, c = fn(z.astype("f"), sizes)
        packet[b], features[b] = a, c
        infer += middle - first
        decode += clock() - middle
        if inspect:
            inspect(b, z, a, c)
    return (
        packet,
        features,
        dict(
            pairs=sum(len(b) for b, _ in labels),
            tokens=int(sum(m.sum() for _, m in labels)),
            padded=sum(len(b) * int(max(m)) for b, m in labels),
            forward=infer,
            decode=decode,
            total=clock() - start,
        ),
    )


def original_spans(study, source, rows):
    with np.load(CACHE / "checks" / "check-input.npz") as file:
        ids = file["ids"][np.arange(N), study.old.pointer]
    with np.load(CACHE / "aperture" / "check_doc.npz") as file:
        ptr, slots = file["ptr"], file["slots"]
        require(
            np.array_equal(np.diff(ptr)[ids], np.diff(source.dp)[rows[:, 1]]),
            "Different source sizes",
        )
    start = ptr[ids]

    def positions(q):
        a, b = q[:, :2].astype(int).T
        return np.column_stack((slots[start + a, 0], slots[start + b - 1, 1]))

    return positions


def assess(name, study, spans, packet, extra):
    change = study.assess(name, packet, extra)
    q = Quote.load(
        dict(pointer=study.old.pointer, packet=packet, extra=extra), study.base.y["lengths"]
    )
    _, outcome = study.after(q)
    both = (study.reference.act.mask == 0) & (outcome.act.mask == 0)
    changed = (spans(study.old.packet) != spans(packet)).any(1)
    require(
        np.all(~changed | (study.old.packet[:, :2] != packet[:, :2]).any(1)), "Unchanged span moved"
    )
    return dict(
        **change, coordinates=int(changed.sum()), returned_coordinates=int((both & changed).sum())
    )


class Compare:
    def __init__(self, labels, scores):
        self.rest = iter(zip(labels, scores, strict=True))
        self.peak = 0.0
        self.mismatch = 0
        self.denom = 0
        self.difference = 0.0

    def __call__(self, b, z, a, c):
        (i, lengths), ref = next(self.rest)
        require(np.array_equal(i, b) and ref.shape == z.shape, "Changed batch")
        valid = np.arange(z.shape[1]) < lengths[:, None]
        require(np.all(z[~valid] == -10000.0), "Unmasked padding")
        delta = abs(z[valid].astype(float) - ref[valid].astype(float))
        self.denom += delta.size
        self.peak = max(float(delta.max()), self.peak)
        self.mismatch += int(np.count_nonzero(delta))
        self.difference += delta.sum()

    def result(self):
        require(next(self.rest, None) is None and self.denom > 0, "Absent logits")
        return dict(
            logits=self.denom,
            changed_logits=self.mismatch,
            mean_error=self.difference / self.denom,
            max_error=self.peak,
        )


def main(cpu):
    mx.set_default_device(mx.cpu if cpu else mx.gpu)
    torch.set_num_threads(1)
    check_seals("FAST-QUOTE-PLAN", "FAST-QUOTE-CODE", "FAST-QUOTE-STATS", "FAST-QUOTE-DEVICE-CODE")
    solvers = {"serial": solve, "parallel": parallel}
    if not cpu:
        solvers["metal"] = linear("metal")
    values = list(diagnostic(solvers))
    stem = "fast_quote_cpu_" if cpu else "fast_quote_gpu_"
    print("solves", len(values), max(v["error"] for v in values), flush=True)
    source, rows, labels, scores = restore()
    study = Decisions()
    spans = original_spans(study, source, rows)
    extension("quote_stats")
    modes = ("torch", "float_host") if cpu else MODES
    active = {}
    times = []
    setup = []
    effects = []
    fingerprint = records("fast_quote_source")[0]["model"]
    for name in modes:
        start = clock()
        if name == "torch":
            model, sha = fitted("exchange")
            p = prepared(source)
        else:
            precision, solver = name.split("_")
            model = Model("exchange", solver, mx.float32 if precision == "float" else mx.float16)
            p = Batch(source)
            sha = digest(model.file)
        require(sha == fingerprint, "Different reader weights")
        active[name] = (model, p)
        loaded = clock()
        if name == "torch":
            old(model, p, rows, labels[:1], None)
        else:
            p.read(model, rows[labels[0][0]], BATCH, True)
        setup.append(dict(method=name, n=N, setup=loaded - start, warm=clock() - loaded, sha=sha))
    rng = np.random.default_rng(945201)
    output = {}
    for rep in range(1 if cpu else 3):
        for slot, name in enumerate(rng.permutation(modes)):
            name = str(name)
            model, p = active[name]
            if name == "torch":
                packet, extra, stat = old(model, p, rows, labels, None)
            else:
                packet, extra, stat = p.read(model, rows, BATCH, True)
            if name in output:
                a, b = output[name]
                require(
                    np.array_equal(a, packet) and np.array_equal(b, extra),
                    "Nonrepeatable proposals",
                )
            output[name] = (packet, extra)
            times.append(dict(rep=rep + 1, slot=slot + 1, method=name, **stat))
            print(name, rep + 1, round(stat["total"], 5), flush=True)
    for name in modes:
        inspect = Compare(labels, scores)
        model, p = active[name]
        if name == "torch":
            packet, extra, _ = old(model, p, rows, labels, inspect)
        else:
            packet, extra, _ = p.read(model, rows, BATCH, True, inspect)
        a, b = output[name]
        require(
            np.array_equal(a, packet) and np.array_equal(b, extra), "Instrumented proposal changed"
        )
        seconds = [v["total"] for v in times if v["method"] == name]
        metric = assess(name, study, spans, packet, extra)
        errors = inspect.result()
        require(
            name != "torch" or (not errors["changed_logits"] and not metric["returns"]),
            "Original network changed",
        )
        effects.append(
            dict(
                **metric,
                **errors,
                median=np.median(seconds),
                minimum=min(seconds),
                maximum=max(seconds),
            )
        )
        print(name, "changes", metric["intervals"], metric["masks"], metric["returns"], flush=True)
    for k, data in (("solves", values), ("times", times), ("setup", setup), ("impact", effects)):
        write(stem + k, data)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["cpu"]), "Usage: [cpu]")
    main(len(sys.argv) == 2)
