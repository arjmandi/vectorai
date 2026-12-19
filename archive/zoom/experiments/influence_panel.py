"""Build the same document-to-word graph on each request, with no evidence access."""

import csv
import time

import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.influence import ALPHA, SYSTEMS, Index, dense, exchange, input_channels, transmit
from src.influence_features import compose, reports, unary
from src.role_features import HOME
from src.role_grade import PRIMARY
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .influence_read import DEPTHS, obtain, paid
from .role_panel import get
from .volume_data import full


def rows(k):
    with (RESULTS / f"influence_{k}.csv").open() as f:
        return list(csv.DictReader(f))


def path(b):
    if b not in titles("val"):
        raise ValueError("Cache only the eight development titles")
    return HOME / f"communication-{b}.npz"


def read_panel(b):
    (r,) = [v for v in rows("val_features") if int(v["book"]) == b]
    if digest(path(b)) != r["sha256"]:
        raise ValueError("Changed features")
    return np.load(path(b), allow_pickle=False)


def extract(table, mask):
    return {k: v[mask] for k, v in table.items()}


def assemble(index, q, ids, s, cost, role, review, depths=DEPTHS, kinds=SYSTEMS[2:], check=False):
    """The ranking and all sender values are fixed before word-graph construction."""
    if (
        len(q) != len(s)
        or s.shape != ids.shape
        or s.shape != cost.shape
        or role.shape != s.shape + (4,)
    ):
        raise ValueError("Unexpected proposals")
    base = unary(s, cost, ids, role)
    graphs = [
        index.graph(t, addresses, score) for t, addresses, score in zip(q, ids, s, strict=True)
    ]
    out = dict(cheap=np.stack([g.cheap for g in graphs]), base=base)
    check_max = 0.0
    for d in depths:
        observed = paid(review, d)
        k, z = observed["k"], observed["z"]
        if k.shape != z.shape or k.shape != (len(q), d):
            raise ValueError("Missing or excessive reviews")
        out[f"obs{d}"] = reports(s, cost, k, z)
        messages = {key: [] for key in kinds}
        if kinds:
            for i, g in enumerate(graphs):
                values = g.transfers(s[i], role[i], k[i], z[i], kinds)
                for key in kinds:
                    messages[key].append(values[key])
                if i == 0 and check:
                    x = g.b
                    h = input_channels(s[i, k[i]], role[i, k[i]], z[i].astype(float))
                    extended = np.zeros((len(x), h.shape[1]))
                    extended[k[i]] = h
                    exact = dense(x, extended, ALPHA)
                    test = transmit(x, exchange(x, ALPHA), h, k[i])
                    check_max = max(check_max, np.max(np.abs(exact - test)))
                    np.testing.assert_allclose(test, exact, rtol=0.0, atol=2e-12)
        for key in kinds:
            out[key + str(d)] = np.stack(messages[key])
    return out, dict(
        questions=len(s),
        positions=s.size,
        channels=sum(g.b.shape[1] for g in graphs),
        blank=sum(int(np.sum(~g.b.any(axis=1))) for g in graphs),
        checks=len(depths) if check else 0,
        maxerr=check_max,
    )


def book(b, data, review, check=True):
    source = full(b)
    want = data["title"] == b
    return assemble(
        Index(source["docs"]),
        source["questions"],
        data["ids"][want],
        data[PRIMARY][want],
        data["words"][want],
        data["role_faces"][want],
        extract(review, want),
        check=check,
    )


def matrix(panel, d, name, loc=None):
    if d not in DEPTHS or name not in SYSTEMS[1:]:
        raise ValueError("Wrong predictor")

    def take(name):
        x = panel[name]
        return x.reshape(-1, x.shape[-1]) if loc is None else x[loc]

    return compose(
        take("base"),
        take("obs" + str(d)),
        take("cheap"),
        None if name == "local" else take(name + str(d)),
    )


def main():
    for item in ("INFLUENCE", "INFLUENCE-FIT", "INFLUENCE-FEATURES"):
        verify(item + ".sha256")
    data = get("val")
    observed = obtain("val", data)
    table = []
    for b in titles("val"):
        start = time.perf_counter()
        values, stats = book(b, data, observed)
        duration = time.perf_counter() - start
        dest = path(b)
        temporary = dest.with_suffix(".stage.npz")
        np.savez_compressed(temporary, **values)
        temporary.replace(dest)
        with np.load(dest, allow_pickle=False) as t:
            for k, v in values.items():
                np.testing.assert_array_equal(t[k], v)
        table.append(
            dict(book=b, **stats, seconds=duration, bytes=dest.stat().st_size, sha256=digest(dest))
        )
        del values
        print(b, round(duration, 3), stats, flush=True)
    write("influence_val_features", table)


if __name__ == "__main__":
    main()
