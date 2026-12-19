"""Actual shortlisting, gathering and scoring from a new matrix of directions."""

import gc
import platform
import sys
import time

import numpy as np

from src.edge_data import digest
from src.fans_cpu import LIBRARY, Library, adversary
from src.fans_menu import CONTROLS, FAMILIES, parse, winners
from src.gauge import K, extend, unit
from src.last_live import Full, best
from src.native import extension
from src.vertex_data import TOTAL, load, ptr, titles
from src.vertex_study import verify

from .fans_train import HOME, prepare, previous_ranks, read, ready, save

DIRECT = "direct"
PACKED = ("six_cb20", "six_cb40")
CONTENDERS = (DIRECT, *LIBRARY, *PACKED)
RUNS = 2


def policies(split):
    menu = read("val_menu")
    all_ = [parse(v["method"]) for v in menu]
    if len(set(all_)) != len(all_) or not all(v in all_ for v in CONTROLS):
        raise ValueError("Check shortlist menu")
    if split == "val":
        return all_
    selected = winners(read("val_totals"))
    chosen = read("val_choices")
    if set(selected) != set(FAMILIES) or [(k, v.name) for k, v in selected.items()] != [
        (r["group"], r["method"]) for r in chosen
    ]:
        raise ArithmeticError("Choices do not correspond to the calibration table")
    return list(dict.fromkeys((*selected.values(), *CONTROLS)))


def diagnostic():
    rows = []
    x, p, q = adversary()
    exact = Full(x, p).full(q, 128)
    for name in LIBRARY:
        lib = Library(x, p, name)
        y = lib.full(q)
        d = np.abs(y - exact)
        rows.append(
            dict(
                method=name,
                original=len(x),
                positions=lib.positions,
                even=y[0],
                odd=y[1],
                even_ref=exact[0],
                odd_ref=exact[1],
                changed=int((d > 1.0e-5).sum()),
                maximum=float(d.max()),
                first=int(np.argmax(y)),
                expected=int(np.argmax(exact)),
            )
        )
        if name != "variable" and d.max() > 1.0e-5:
            raise ArithmeticError("Check numerical child")
    return rows


class Controls:
    def __init__(self, x, p, split):
        t = time.perf_counter()
        normalized = unit(x)
        self.master = Full(normalized, p)
        self.rows = [
            dict(
                method=DIRECT,
                setup=time.perf_counter() - t,
                live=self.master.size,
                positions=len(x),
            )
        ]
        self.lib = {}
        self.packed = None
        if split == "val":
            return
        from src.gauge_backend import Program

        for name in LIBRARY:
            t = time.perf_counter()
            model = Library(normalized, p, name)
            self.rows.append(
                dict(
                    method=name,
                    setup=time.perf_counter() - t,
                    live=model.size,
                    positions=model.positions,
                )
            )
            self.lib[name] = model
        t = time.perf_counter()
        self.packed = Program(extend("six", x, normalized), p)
        self.rows.append(
            dict(
                method="six",
                setup=time.perf_counter() - t,
                live=self.packed.packed_bytes + self.packed.flat_bytes,
                positions=len(x),
            )
        )

    def search(self, x, name):
        q = unit(x)
        if name == DIRECT:
            y = self.master.full(q, 128)
            idx = best(y, K)
            return idx, y[idx]
        if name in PACKED:
            ids, _, _ = self.packed.search(extend("six", x, q), 0.2 if name == "six_cb20" else 0.4)
            return ids, None
        return self.lib[name].top(q)


def shortlist(raw, policy, book, teacher):
    q = unit(raw)
    y, width, gap = book.read(q, policy.rule)
    bought = policy.gate.choose(y)
    scores = teacher.prepare(q).read(bought)
    ix = np.lexsort((bought, -scores))[:K]
    return bought[ix], scores[ix], bought, width, gap


def measure(label, policy, book, controls, requests, p):
    elapsed = np.empty(len(requests), np.int64)
    ids = np.empty((len(requests), K), "<u2")
    scores = np.zeros((len(requests), K), float)
    width = np.full(len(requests), 32, "i")
    loss = np.zeros(len(requests), float)
    checked = np.full(len(requests), len(p) - 1, "i")
    work = np.full(len(requests), int(p[-1]), "i")
    lengths = np.diff(p)
    if label in PACKED:
        checked.fill(-1)
        work.fill(-1)
    for i, raw in enumerate(requests):
        if policy is None:
            start = time.perf_counter_ns()
            addr, values = controls.search(raw, label)
            elapsed[i] = time.perf_counter_ns() - start
        else:
            start = time.perf_counter_ns()
            addr, values, bought, k, delta = shortlist(raw, policy, book, controls.master)
            elapsed[i] = time.perf_counter_ns() - start
            checked[i] = len(bought)
            work[i] = lengths[bought].sum()
            width[i] = k
            loss[i] = delta
        ids[i] = addr
        if values is not None:
            scores[i] = values
    if (
        ids.max() >= len(p) - 1
        or np.any(np.diff(np.sort(ids.astype(int), axis=1), axis=1) == 0)
        or not np.isfinite(scores).all()
        or np.any(np.diff(scores, axis=1) > 0)
        or elapsed.min() <= 0
    ):
        raise ArithmeticError("Malformed reply")
    return ids, scores, elapsed, width, loss, checked, work


def file(b):
    return HOME / f"book-{b}.npz"


def store(b, labels, tapes):
    values = dict(keys=np.array(labels))
    for j, key in enumerate(("ids", "score", "ns", "width", "gap", "bought", "work")):
        values[key] = np.stack(
            [np.stack([tapes[t, name][j] for name in labels], axis=1) for t in range(RUNS)]
        )
    if any(not np.array_equal(v[0], v[1]) for k, v in values.items() if k not in ("keys", "ns")):
        raise ArithmeticError("Response or work changed on repetition")
    f = file(b)
    temp = f.with_suffix(".stage.npz")
    np.savez_compressed(temp, **values)
    temp.replace(f)
    return digest(f)


def run_book(split, b, policies_, shared, calibration):
    q = load(b, "ask")
    x = load(b)
    p = ptr(b)
    book, record, info = prepare(split, b, shared, calibration)
    del record
    controls = Controls(x, p, split)
    del x
    gc.collect()
    menu = {r.name: r for r in policies_}
    if split == "test":
        menu.update(dict.fromkeys(CONTENDERS))
    before, _ = previous_ranks(split, b)
    truth = before["direct"]
    labels = tuple(menu)
    rotations = list(labels)
    np.random.default_rng(7464 + b).shuffle(rotations)
    history = {}
    costs = []
    for run in range(RUNS):
        for rank, label in enumerate(rotations if run == 0 else rotations[::-1]):
            tape = measure(label, menu[label], book, controls, q, p)
            ids, _, ns, width, loss, checked, work = tape
            if label in (DIRECT, *PACKED) and not np.array_equal(ids, before[label]):
                raise ArithmeticError(("Different public or direct output", label, b))
            match = (ids[:, :, None] == truth[:, None, :]).any(axis=2)
            costs.append(
                dict(
                    book=b,
                    run=run,
                    order=rank,
                    method=label,
                    n=len(q),
                    seconds=ns.sum() * 1.0e-9,
                    width=int(width.sum()),
                    deficit=loss.sum(),
                    checked=int(checked.sum()),
                    positions=int(work.sum()),
                    ordered=int((ids == truth).all(axis=1).sum()),
                    retained=int(match.sum()),
                    same=int(match.all(axis=1).sum()),
                    first=int((ids[:, 0] == truth[:, 0]).sum()),
                )
            )
            history[run, label] = tape
    sha = store(b, labels, history)
    return (
        costs,
        [dict(book=b, **r) for r in controls.rows],
        dict(book=b, n=len(q), groups=len(p) - 1, positions=int(p[-1]), sha256=sha, **info),
    )


def summarize(split, methods, costs):
    out = []
    for name in methods:
        block = [r for r in costs if r["method"] == name]
        n = sum(r["n"] for r in block)
        if (
            n != RUNS * TOTAL[split][0]
            or len(block) != RUNS * len(titles(split))
            or len({(r["book"], r["run"]) for r in block}) != len(block)
        ):
            raise ArithmeticError("Missing or repeated measurements")

        def total(k, block=block):
            return sum(r[k] for r in block) / RUNS

        out.append(
            dict(
                method=name,
                n=n // RUNS,
                exact=total("ordered") * RUNS / n,
                overlap=total("retained") * RUNS / (K * n),
                same=total("same") * RUNS / n,
                first=total("first") * RUNS / n,
                seconds=total("seconds"),
                width=total("width") * RUNS / n,
                gap=total("deficit") * RUNS / n,
                initial=sum(r["seconds"] for r in block if r["run"] == 0),
                reverse=sum(r["seconds"] for r in block if r["run"] == 1),
                checked=total("checked") * RUNS / n,
                positions=total("positions") * RUNS / n,
            )
        )
    return out


def main(split):
    from src.fans_cpu import release
    from src.gauge_backend import release as packed

    atlas, calibration = ready(split)
    verify("FANS-MENU.sha256", ("results/fans_val_menu.csv",))
    for k in ("fans", "vertices", "last"):
        extension(k)
    hardware = dict(
        **release(), **packed(), device=platform.processor(), machine_os=platform.mac_ver()[0]
    )
    HOME.mkdir(exist_ok=True, parents=True)
    save(split + "_hardware", [hardware])
    save(split + "_padding", diagnostic())
    selections = policies(split)
    methods = [s.name for s in selections]
    if split == "test":
        methods.extend(CONTENDERS)
    shots = []
    setups = []
    meta = []
    clock = time.perf_counter()
    for b in titles(split):
        out, bills, details = run_book(split, b, selections, atlas, calibration)
        shots.extend(out)
        setups.extend(bills)
        meta.append(details)
        print(split, b, len(out), round(time.perf_counter() - clock, 3), flush=True)
    for key, table in (("cost", shots), ("prepare", setups), ("records", meta)):
        save(split + "_" + key, table)
    totals = summarize(split, methods, shots)
    save(split + "_totals", totals)
    if split == "val":
        selected = winners(totals)
        save("val_choices", [dict(group=k, method=v.name) for k, v in selected.items()])
        for g, v in selected.items():
            print(g, v.name, flush=True)
    else:
        for t in totals:
            print(t["method"], round(t["exact"], 4), round(t["overlap"], 4), round(t["seconds"], 4))


if __name__ == "__main__":
    main(sys.argv[1])
