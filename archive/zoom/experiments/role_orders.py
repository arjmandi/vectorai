"""Frozen displays on new requests. This module never calls the label reader."""

import time

import numpy as np

from src.edge_data import digest
from src.role_features import HOME, KEYS
from src.role_grade import LAWS, RULES, PRICES, PRIMARY
from src.role_policy import CAPS, Allocation
from src.vertex_study import verify

from .common import write
from .role_panel import get, law, settings


def address(key):
    if key not in (*KEYS, *(name + "_" + k for name in LAWS for k in RULES)):
        raise ValueError("Check ranking")
    return HOME / ("orders-" + key + ".npz")


def package(data, plans, name, p, selected):
    result = []
    for row in plans:
        if row["law"] != name:
            continue
        method = row["method"]
        rule = row["rule"]
        source = row["source"]
        fee = float(row["price"])
        if (
            source not in KEYS
            or fee not in PRICES
            or (method != (source if rule == "plain" else name + "_" + rule))
            or (rule != "plain" and source != PRIMARY)
        ):
            raise ValueError("Unknown frozen selection")
        t = time.perf_counter()
        values = {}
        p.raw = data[source]
        for mode in CAPS:
            bill = p.allocate(data["words"], mode, rule, fee)
            for k, v in vars(bill).items():
                values[mode + "_" + k] = v
        elapsed = time.perf_counter() - t
        p.raw = data[PRIMARY]
        target = address(method)
        tmp = target.with_suffix(".stage.npz")
        np.savez_compressed(tmp, **values)
        tmp.replace(target)
        with np.load(target, allow_pickle=False) as t:
            for k, v in values.items():
                np.testing.assert_array_equal(t[k], v)
        result.append(
            dict(
                method=method,
                law=name,
                rule=rule,
                source=source,
                price=fee,
                T=selected[0],
                beta=selected[1],
                requests=len(p.raw),
                seconds=elapsed,
                sha256=digest(target),
            )
        )
    return result


def read(key, sha, words):
    path = address(key)
    if digest(path) != sha:
        raise ValueError("Replaced selection")
    with np.load(path, allow_pickle=False) as t:
        for mode, limits in CAPS.items():
            b = Allocation(**{k: t[mode + "_" + k] for k in Allocation.__dataclass_fields__})
            b.verify(np.ones_like(words) if mode == "rank" else words, limits)
            yield mode, b


def main():
    verify("ROLES-DISPLAY.sha256")
    data = get("test")
    plans, laws = settings()
    rows = []
    for name, pair in laws.items():
        p = law(data, pair, name)
        rows.extend(package(data, plans, name, p, pair))
        print(name, len(rows), flush=True)
    if len(rows) != 26 or len(set(r["method"] for r in rows)) != 26:
        raise ValueError("Incomplete decision panel")
    write("role_orders", rows)


if __name__ == "__main__":
    main()
