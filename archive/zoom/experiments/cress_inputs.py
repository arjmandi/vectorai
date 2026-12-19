"""Rebuild address features and source similarities from original forecasts. No response inputs."""

import sys
from time import perf_counter as clock

import numpy as np

from src.cress_source import FORECASTS, KERNELS, laws, source
from src.data import CACHE
from src.freesia import displays, prepare
from src.freesia_book import PRIMARY, identity
from src.guten import Shelf, check
from src.magnolia_display import assignments
from src.peony import Graph
from src.poppy_store import PER, graph, inventory
from src.tulip import save
from src.velocity_store import check_seals

from .azalea_display import restore as old
from .azalea_predict import fetch as earlier
from .common import write
from .guten_data import catalog, inputs
from .magnolia_display import restore as new
from .magnolia_inputs import tokenizer
from .magnolia_predict import fetch as latest
from .rooted_data import tab

HOME = CACHE / "cress"


def file(k, name="source"):
    return HOME / (str(k) + "-" + name + ".npz")


def bundles(split):
    check_seals(
        "CRESS-PLAN",
        "CRESS-SOURCE-PLAN",
        "CRESS-SOURCE-CODE",
        "CRESS-INPUT-CODE",
        "GUTEN-DATA",
        "POPPY-FIELD-CODE",
        "POPPY-FEATURE-CODE",
        "POPPY-STORE-CODE",
        "PEONY-CORE",
    )
    for tag in ("AZALEA", "MAGNOLIA"):
        check_seals(
            tag + "-DISPLAY-CODE",
            tag + "-FORECAST-CODE",
            tag + "-" + split.upper() + "-SPANS",
            tag + "-" + split.upper() + "-DISPLAYS",
        )
    check_seals("FREESIA-COMBINED" if split == "test" else "POPPY-VAL-READ")
    t = tokenizer()
    tables = [
        tab(k + "_" + split + "_" + f)
        for k in ("azalea", "magnolia")
        for f in ("spans", "displays")
    ]
    grants = tab("freesia_combined_reads" if split == "test" else "poppy_val_reads")
    for m, r, a, b, c, d, receipt in zip(
        catalog(split), inventory(split), *tables, grants, strict=True
    ):
        check(a["sha"] == b["forecast"] == c["previous"] and c["sha"] == d["forecast"])
        check(receipt["book"] == m["book"] == r["book"] and receipt["sha"] == r["source"])
        yield m, r, a, b, c, d, receipt, t


def make(m, r, a, b, c, d, receipt, t):
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    groups = [("azalea", old(m, b)), ("magnolia", new(m, d))]
    raw = prepare(shelf, book.questions, groups, PRIMARY, t)
    check(raw.key() == receipt["inputs"])
    names, options = displays(groups, PRIMARY)
    layout, policies, _, _ = graph(r, False)
    use = [names.index(k) for k in policies]
    gain = np.concatenate([g["gain"] for _, g in groups], axis=1)[:, use]
    one = earlier(m, a)
    two = assignments(latest(m, c))
    setup = clock()
    x = []
    kernel = []
    prompt = []
    ios = []
    mins = []
    checks = 0
    fields = None
    for i, edges in enumerate(layout.links()):
        g = Graph.make(options[i, use], [not k.endswith("__independent") for k in policies])
        check(np.array_equal(g.index, layout.index[i]))
        check(all(np.array_equal(e, k) for e, k in zip(g.edges, edges, strict=True)))
        ids = np.empty(sum(g.widths), dtype="i")
        where = g.index + np.r_[0, np.cumsum(g.widths[:-1])]
        ids[where] = raw.lookup[i, use]
        check(np.array_equal(ids[where], raw.lookup[i, use]) and (raw.question[ids] == i).all())
        io = [len(raw.ids[k]) for k in ids]
        current, v, K, minimum, n = source(
            book.questions[i], shelf, g, io, policies, laws(one, two, i), gain[i]
        )
        if fields is None:
            fields = current
        check(fields == current and np.array_equal(v[:, fields.index("input")], io))
        x.append(v)
        kernel.append(K.reshape(len(KERNELS), -1))
        prompt.extend(ids.tolist())
        ios.extend(io)
        mins.append(minimum)
        checks += n
    unique, ptr = np.unique(prompt, return_inverse=True)
    check(len(unique) == int(r["physical"]) - int(r["blank_calls"]))
    result = dict(
        fields=np.asarray(fields),
        x=np.vstack(x),
        kernels=np.asarray(KERNELS),
        cov=np.concatenate(kernel, axis=1),
        nodes=np.asarray(prompt, "i"),
        prompts=ptr.astype("i"),
        io=np.asarray(ios, "i"),
        signature=np.asarray([identity(raw.ids[j]) for j in unique], "S64"),
        physical=np.asarray([len(raw.ids[j]) for j in unique], "i"),
        sizes=layout.sizes,
        policies=np.asarray(policies),
    )
    check(np.array_equal(result["physical"][result["prompts"]], result["io"]))
    return result, min(mins), checks, setup


def main(split):
    check(split in ("val", "test"))
    HOME.mkdir(exist_ok=True)
    rows = []
    for args in bundles(split):
        m, r, a, _, c, *_ = args
        start = clock()
        output, eig, n, setup = make(*args)
        end = clock()
        path = file(m["book"])
        stamp = save(path, output)
        check(n == PER * len(FORECASTS) * 15)
        rows.append(
            dict(
                split=split,
                book=m["book"],
                source=m["input"],
                layout=r["sha"],
                prior=a["sha"],
                new=c["sha"],
                questions=PER,
                nodes=len(output["x"]),
                features=output["x"].shape[1],
                verified=n,
                physical=len(output["physical"]),
                inputs=output["physical"].sum(),
                kernels=output["cov"].shape[1],
                eigen=eig,
                setup=setup - start,
                calculate=end - setup,
                bytes=path.stat().st_size,
                sha=stamp,
            )
        )
        print(split, len(rows), m["book"], len(output["x"]), n, round(end - start, 3), flush=True)
    write("cress_" + split + "_source", rows)
    print("verified", split, len(rows), sum(r["verified"] for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
