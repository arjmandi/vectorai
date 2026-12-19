"""Fixed-width addresses and the same two nested display policies for every score."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .novel_control_data import CAPS
from .novel_control_place import Display
from .response_audit import CONTROLS, SOLVERS, SOURCES, WRITE, check


@dataclass(frozen=True)
class Method:
    writer: str
    address: str
    reader: str
    format: str

    def name(self):
        return "__".join([self.writer, self.address, self.reader, self.format])


def methods():
    result = []
    for k in CONTROLS:
        for form in ("packed", "means", "center"):
            result.append(Method(k, k, k, form))
    result.append(Method("hidden", "hidden", "hidden", "legacy"))
    for writer in SOURCES:
        for a in WRITE:
            for r in SOLVERS:
                result.append(Method(writer, a, r, "packed"))
                if r in WRITE:
                    result.extend([Method(writer, a, r, "means"), Method(writer, a, r, "center")])
    check(len(set(z.name() for z in result)) == len(result) == 226)
    return result


def mode_layout(n):
    return {k: np.tile(np.array(limits, dtype="i"), (n, 1)) for k, limits in CAPS.items()}


def arrange(x, ids, words, caps):
    check(x.shape == ids.shape and x.shape[1] == len(words) and np.isfinite(x).all())
    order = np.argsort(-x, axis=1, kind="stable")[:, :32]
    check(order.shape == (len(x), 32) and 32 <= len(words) < 65536)
    packed = {}
    place = extension("novel_control").place
    for stage, limits in caps.items():
        seen, spent = place(ids, x.astype("d", copy=False), words, limits)
        check(np.all(np.diff(spent, axis=1) >= 0) and np.all(spent <= limits))
        check(seen.ndim == 1 and (len(seen) < 2 or np.all(seen[1:] > seen[:-1])))
        packed[stage] = seen, spent
    return order.astype(np.uint16), packed


def bundle(menu, ranked, layouts):
    labels = [m.name() for m in menu]
    check(len(ranked) == len(menu) and len(labels) == len(set(labels)))
    data = dict(labels=np.asarray(labels), orders=np.stack(ranked))
    for stage, items in layouts.items():
        check(len(items) == len(menu))
        key, paid = zip(*items, strict=True)
        data[stage + "_release"] = np.concatenate(key)
        data[stage + "_stop"] = np.cumsum([0, *map(len, key)])
        data[stage + "_cost"] = np.stack(paid)
    return data


def displays(data, menu, stage):
    labels = tuple(x.name() for x in menu)
    check(list(data["labels"]) == list(labels))
    edges = data[stage + "_stop"]
    all_packed = data[stage + "_release"]
    check(len(edges) == len(menu) + 1 and edges[0] == 0 and edges[-1] == len(all_packed))
    check((np.diff(edges) >= 0).all())
    items = [all_packed[a:b] for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return Display(
        labels,
        tuple(m.format for m in menu),
        items,
        data[stage + "_cost"],
        mode_layout(data["orders"].shape[1])[stage],
    )
