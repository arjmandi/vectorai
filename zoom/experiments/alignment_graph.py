"""Reference-free generation of a common whole-source graph and score controls."""

import argparse
import time

import numpy as np
from catboost import CatBoostRegressor

from src.alignment import integrate
from src.alignment_fit import reverse_slots
from src.alignment_graph import Graph, endpoints, estimates, layouts
from src.overview import BUDGETS

from .alignment_data import parts
from .alignment_fit import AREA, MEAN, predictions
from .alignment_states import VARIANTS, descriptors, params
from .common import write
from .edit_build import features
from .edit_fit import NODES
from .edit_scores import read_model
from .ladder_data import VALID

LEVELS = (1, 2, 4, 8, 16, 32)
SOURCES = ("area", "change", "prior")


def destination(part, i):
    return AREA / f"card-{part}-{i}.npz"


def base():
    with np.load(MEAN) as f:
        return integrate(f["basis"])


def aux(part):
    with np.load(predictions(part)) as a:
        names = a["names"]
        ptr = a["ptr"]
        data = {k: a[k] for k in a if k not in ("names", "ptr")}

    def row(i, ident):
        if names[i] != ident:
            raise ValueError("Check calibration records")
        return {k: x[ptr[i] : ptr[i + 1]] for k, x in data.items()}

    return row


def packed(part):
    read = aux(part)
    for doc, obs in features(part):
        yield doc, obs, read(doc.i, doc.identifier)


def rows(data, shape, doc, obs):
    count, size = endpoints(data)
    local = obs.sentence[:, 7:10].astype("d")
    n = np.asarray(
        [
            sum(doc.z[doc.group.positions[a:b]])
            for a, b in zip(
                np.r_[0, doc.group.length.cumsum()[:-1]], doc.group.length.cumsum(), strict=True
            )
        ],
        "i",
    )
    table = estimates(shape, data) * count.T[:, :, None, None]
    g, stats = layouts(table, local, doc.group.length, n, count, size)
    for k, m in enumerate(g.masks):
        if (m @ doc.group.length > BUDGETS[k]).any():
            raise ValueError("Over budget")
    return g, n, stats


def fixed_split(g, table, amount, n, kind):
    # Compare max over all cut points with a single estimate of those cuts.
    out = []
    k = table.shape[-1] - 1
    for j, m in enumerate(g.masks):
        size = m * (
            np.ones_like(n) if kind == "unit" else (n + 1 if kind == "length" else amount[:, j])
        )
        total = size.sum(1)
        p = np.rint(size.cumsum(1) * k / (total[:, None].clip(min=1.0e-12))).astype("i")
        q = np.column_stack([np.zeros(len(p), "i"), p[:, :-1]])
        value = (table[j, np.arange(len(n))[None, :], q, p] * m).sum(1)
        out.append(value)
    return out


class StateModels:
    def __init__(self):
        self.banks = {(kind, j): read_model(kind, j) for kind in NODES for j in range(3)}
        self.new = {
            (kind, j): CatBoostRegressor().load_model(str(params(kind, j)))
            for kind in VARIANTS
            for j in range(3)
        }

    def score(self, g, doc, obs):
        out = {}
        for j, x in enumerate(descriptors(doc, obs, g)):
            raw = x - x.mean(0)
            out.setdefault("quotes", []).append(x[:, 0].astype("d"))
            for k in NODES:
                net, z = self.banks[k, j]
                y = net.predict(raw if k == "center" else x, thread_count=1) * z
                out.setdefault("old_" + k, []).append(y)
            for k in VARIANTS:
                y = self.new[k, j].predict(raw if k == "centered" else x, thread_count=1)
                out.setdefault("whole_" + k, []).append(y)
        for group, names in [("old", NODES), ("whole", VARIANTS)]:
            out[group + "_ensemble"] = [
                np.mean([out[f"{group}_{k}"][j] for k in names], axis=0) for j in range(3)
            ]
        out["all_states"] = [
            (a + b) * 0.5 for a, b in zip(out["old_ensemble"], out["whole_ensemble"], strict=True)
        ]
        return out


def evaluate(g, n, shape, data, seed):
    out = {}
    a, t = endpoints(data)
    for rule in ("sum", "max", "euclidean", "root"):
        out["scalar_" + rule] = g.times(n, t, g.simple(a, rule))
    profiles = {mode: estimates(shape, data, mode) for mode in SOURCES}
    for mode, v in profiles.items():
        table = v * a.T[:, :, None, None]
        for k in LEVELS:
            out[f"{mode}_{k}"] = g.times(n, t, g.match(table, k))
        if mode == "prior":
            continue
        rng = np.random.default_rng(seed)
        disturbed = v[:, rng.permutation(len(n))] * a.T[:, :, None, None]
        out[mode + "_permuted"] = g.times(n, t, g.match(disturbed))
        out[mode + "_reversed"] = g.times(n, t, g.match(reverse_slots(table)))
        for key in ("unit", "length", "estimated"):
            out[f"{mode}_fix_{key}"] = g.times(n, t, fixed_split(g, table, a, n, key))
        for heat in (0.35, 0.65, 2.0):
            changed = estimates(shape, data, mode, heat) * a.T[:, :, None, None]
            out[f"{mode}_temp_{heat:g}"] = g.times(n, t, g.match(changed))
    for name in ("count", "direct", "mix"):
        for channel in (0, 1, 2):
            c, b = endpoints(data, name, channel)
            for rule in ("sum", "euclidean"):
                out[f"scalar_{name}_{channel}_{rule}"] = g.times(n, b, g.simple(c, rule))
            if name == "mix" and channel == 2:
                continue
            for key, field in profiles.items():
                v = field * c.T[:, :, None, None]
                out[f"{key}_{name}_{channel}"] = g.times(n, b, g.match(v))
    return out


def write_case(g, doc, scores, n):
    array = np.stack([np.concatenate(v) for v in scores.values()])
    if not np.isfinite(array).all():
        raise ValueError("Invalid response")
    np.savez(
        destination(doc.part, doc.i),
        count=n,
        identifier=np.array(doc.identifier),
        size=g.paths.size,
        mask=np.packbits(np.vstack(g.masks), axis=1),
        methods=np.array(list(scores)),
        values=array,
    )


def read_case(p, i, ident):
    with np.load(destination(p, i)) as a:
        if str(a["identifier"].item()) != ident:
            raise ValueError("Wrong document")
        n = a["count"]
        s = a["size"]
        m = np.unpackbits(a["mask"], axis=1, count=len(n)).astype(bool)
        levels = [
            [tuple(np.flatnonzero(b).tolist()) for b in row] for row in np.split(m, s.cumsum()[:-1])
        ]
        g = Graph.build(levels, len(n))
        scores = {
            str(k): np.split(v, s.cumsum()[:-1])
            for k, v in zip(a["methods"], a["values"], strict=True)
        }
        return g, n, scores


def run(phase):
    shape = base()
    state = StateModels()
    log = []
    t = time.perf_counter()
    for part in parts() if phase == "test" else VALID:
        for doc, obs, data in packed(part):
            a = time.perf_counter()
            g, n, stats = rows(data, shape, doc, obs)
            b = time.perf_counter()
            ranks = state.score(g, doc, obs)
            c = time.perf_counter()
            fields = evaluate(g, n, shape, data, doc.i + 1531)
            d = time.perf_counter()
            library = {**ranks, **fields}
            if phase != "pilot":
                write_case(g, doc, library, n)
                if doc.i == 0:
                    h, q, got = read_case(part, 0, doc.identifier)
                    assert g.levels == h.levels and np.array_equal(n, q)
                    for key, v in library.items():
                        for s, u in zip(v, got[key], strict=True):
                            assert np.array_equal(s, u)
            log.append(
                dict(
                    part=part,
                    index=doc.i,
                    units=len(n),
                    short=g.paths.size[0],
                    medium=g.paths.size[1],
                    long=g.paths.size[2],
                    paths=g.paths.count,
                    controls=len(ranks),
                    grid=len(fields),
                    build=b - a,
                    states=c - b,
                    fields=d - c,
                    **stats,
                )
            )
            if phase == "pilot":
                print(log[-1], flush=True)
                if doc.i == 3:
                    return
            elif doc.i % 48 == 0:
                print(part, doc.i, len(log), round(time.perf_counter() - t, 3), flush=True)
        write("alignment_graph_" + phase, log)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("phase", choices=["pilot", "val", "test"])
    run(arg.parse_args().phase)
