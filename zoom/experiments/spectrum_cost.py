"""Bill live calls, numeric records and source files. Extrapolate separately."""

import numpy as np

from src.spectrum_live import BASIC, CLOCKS, MENU, OLD, QUEUE, STATIC
from src.spectrum_reader import CHEAP, DENSE, PLAIN, POSITION, TARGET
from src.spectrum_stats import FIXED_PLANS, report
from src.static_tables import Table

from .common import write
from .spectrum_fit import DICT, ROOTS, read
from .spectrum_grade import ALL, FIELDS, PRIOR, run, work


def requirements(k):
    if k not in MENU:
        raise ValueError(k)
    if k in OLD:
        tag = k.split("_")[0]
        return "old", tag == "pairs", "old", ["old_" + tag]
    name = TARGET if k == "scan" or k not in STATIC + BASIC else k
    base = "plain" if name in PLAIN or name == "lexical" else "expanded"
    field = ("sse" if name == "sse" else "field") if name in DENSE else ""
    trees = [] if name in BASIC else ["new_" + name]
    if k not in STATIC + BASIC:
        trees.append("new_" + CHEAP)
    return base, name in POSITION, field, trees


def source_cost(name, book):
    base, pair, mode, _ = requirements(name)
    if base == "old":
        time = float(book["old_base"]) + pair * float(book["old_pairs"])
        archive = int(book["old_bytes"]) + pair * int(book["old_pair_bytes"])
    else:
        time = float(book["terms"]) + float(book[base]) + pair * float(book["positions"])
        archive = int(book[base + "_bytes"]) + pair * int(book["position_bytes"])
        if mode:
            time += float(book["sse"]) + (mode == "field") * float(book["solve"])
            archive += int(book[mode + "_bytes"])
    size = int(book["text_bytes"])
    return time, archive, archive + pair * int(book["position_active"]), size


def shared(name, hw, stock):
    base, _, mode, trees = requirements(name)
    sources = [k for k in ROOTS if (bool(mode) if k == "sse" else base != "plain")]
    startup = sum(float(hw["load_" + k]) for k in sources) + sum(
        float(hw[t + "_load"]) for t in trees
    )
    archive = sum(stock[k][0] for k in sources) + sum(int(hw[t + "_bytes"]) for t in trees)
    active = sum(stock[k][1] for k in sources) + sum(int(hw[t + "_active"]) for t in trees)
    return startup, archive, active


def models(hw):
    stock = {}
    for k in ROOTS:
        files = ("model.safetensors", "tokenizer.json") + (
            ("config.json",) if k == "shimmer" else ()
        )
        stored = sum((DICT / k / x).stat().st_size for x in files)
        active = int(hw["bytes_" + k]) + int(hw["tokenizer_" + k])
        if k == "shimmer":
            t = Table(DICT / k, k)
            active += t.diagonal.nbytes + t.query.nbytes
        stock[k] = stored, active
    return stock


def ledger(books, hw, stock, quality, a, score):
    rows = []
    n = len(score)
    ref = np.array([float(quality[PRIOR[0]][k]) for k in ("hit", "complete")])
    for j, k in enumerate(MENU):
        writer, stored, active, text = np.sum([source_cost(k, b) for b in books], axis=0)
        loading, disk, ram = shared(k, hw, stock)
        calls = score[:, j, FIELDS.index("seconds")]
        time = a["clocks"][:, :, j, : len(CLOCKS)].mean(axis=0) * 1.0e-9
        charge = float(a["charge"][:, QUEUE.index(k)].mean() * 1e-9) if k in QUEUE else 0.0
        np.testing.assert_allclose(time[:, 0].sum() + charge, calls.sum(), atol=1.0e-10)
        values = work(a["books"], time).mean(0)
        observed = np.array([float(quality[k][t]) for t in ("hit", "complete")])
        wavg = float(quality[k]["seconds"])
        rows.append(
            dict(
                name=k,
                n=n,
                fit_excluded=1,
                writing=writer,
                load=loading,
                billing=charge,
                service=calls.sum(),
                total=writer + loading + calls.sum(),
                same_mix=calls.mean(),
                work_weight=wavg,
                **dict(zip(CLOCKS[1:], values[1:], strict=True)),
                before_calibration=values[0],
                stored=int(stored),
                active=int(active),
                text=int(text),
                shared=disk,
                shared_active=ram,
                payload=int(stored + disk + text),
                strict=int(np.all(observed >= ref)),
                within_one=int(np.all(observed >= ref - 0.01)),
                minimum_margin=min(observed - ref),
            )
        )
    return rows


def extrapolate(costs, nbooks):
    rows = []
    for scope, count in [
        ("measured", costs[0]["n"]),
        ("collection", 10000),
        ("edition", nbooks * 10000),
    ]:

        def price(row, scope=scope, count=count):
            avg = row["same_mix"] if scope == "measured" else row["work_weight"]
            return row["writing"] + row["load"] + avg * count

        direct = [item for item in costs if item["name"] in FIXED_PLANS and item["within_one"]]
        for r in costs:
            choices = [z for z in direct if z["name"] != r["name"]]
            fastest = min(choices, key=price) if choices else None
            before = next(z for z in costs if z["name"] == OLD[0])
            rows.append(
                dict(
                    name=r["name"],
                    scope=scope,
                    requests=count,
                    seconds=price(r),
                    within_one=r["within_one"],
                    old=price(before),
                    old_ratio=price(before) / price(r),
                    cheapest=fastest["name"] if fastest else "",
                    least=price(fastest) if fastest else "",
                    ratio=price(fastest) / price(r) if fastest else "",
                )
            )
    return rows


def cost():
    a, t, s = run("test")
    output = report(a, t, s, ALL, FIELDS, PRIOR)
    pre = "spectrum_test_"
    books = read(pre + "creation")
    hardware = read(pre + "hardware")[0]
    scores = {r["name"]: r for r in read(pre + "quality") if r["subset"] == "all"}
    stored = ledger(books, hardware, models(hardware), scores, a, s)
    for k, v in output.items():
        write(pre + k, v)
    write(pre + "inventory", stored)
    write(pre + "volume", extrapolate(stored, len(books)))
    print(
        "counts",
        len(a["books"]),
        len(stored),
        len(output["paired"]),
        len(output["mixtures"]),
        flush=True,
    )


if __name__ == "__main__":
    cost()
