"""Causal traces over the public numerical data. No scoring annotations."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check, nested
from src.guten_acquire import MENU, pack
from src.guten_inspect import full
from src.velocity_store import check_seals
from src.veto import MODES, RATIOS, Evidence, inspect

from .common import write
from .guten_certificate import FILE as RESPONSES
from .guten_certificate import decode
from .reader_replay import records
from .veto_inputs import FILE as SUPPORT

PATH = OUT / "veto-views.npz"
AT = MENU.index("choose_cap2")
SELECT = tuple(k for k in MODES if k not in ("middle", "same_score", "same_address"))


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def source():
    check_seals(
        "VETO-PLAN",
        "VETO-CORE",
        "VETO-INPUTS",
        "VETO-VIEWS-CODE",
        "GUTEN-CERTIFICATES",
        "GUTEN-TEST-ORDERS",
        "GUTEN-WINDOWS",
        "GUTEN-INSPECT",
    )
    z = arrays(SUPPORT)
    ids = z["ref"]
    check(ids.shape == (60, 30, 32) and 0 <= ids.min() and ids.max() < len(z["src"]))
    check(z["ptr"][0] == 0 and z["ptr"][-1] == len(z["ends"]) and (np.diff(z["ptr"]) > 0).all())
    old = arrays(OUT / "guten-test-orders.npz")
    check(np.array_equal(z["books"][:, 0], old["book"]))
    paid = arrays(RESPONSES)
    check(np.array_equal(z["src"][ids], paid["left"]))
    times = np.zeros((len(MODES), 60))
    for j, (book, n) in enumerate(z["books"]):
        yield int(book), j, times[:, j], list(cases(z, paid, old, j, int(n)))


def cases(z, paid, old, j, n):
    for i, ids in enumerate(z["ref"][j]):
        p, t = decode({k: a[j, i] for k, a in paid.items()}, n)
        lists = [
            z["ends"][slice(*z["ptr"][item : item + 2])].astype("i4") + z["src"][item]
            for item in ids
        ]
        known = Evidence.from_lists(p, lists)
        # Verification only. A separate service instance is created for every method.
        audit = known.new()
        for u, terms in enumerate(t):
            audit.reveal(u, terms.spans, terms.weight)
        ref = full(t, n)
        a, b = audit.incumbent()
        check(np.array_equal(ref.x, a) and np.array_equal(ref.gain, b))
        check(
            np.array_equal(ref.x, old["starts"][j, i, AT])
            and np.array_equal(ref.gain, old["gain"][j, i, AT])
        )
        bill = old["bill"][j, i, :, 0]
        check((bill > 0).all())
        yield known, t, bill, ref, old["ordered"][j, i, AT]


def tracks(public, private, fee, ref, origin, times, i):
    previous = seen = None
    for j, name in enumerate(MODES):

        def acquire(index, replies=private, log=None):
            if log is not None:
                log.append(index)
            return replies[index]

        asked = []
        start = clock()
        z = inspect(public, lambda u, ask=acquire, seq=asked: ask(u, log=seq), name)
        times[j] += clock() - start
        check(z.order == tuple(asked) and len(asked) == len(set(asked)))
        if name == "middle":
            check(np.array_equal(pack(z.order), origin))
            seen = z.order
        if name.startswith("same_"):
            check(z.order == seen[: len(z.order)])
        if name == "same_address":
            check(len(z.order) <= len(previous.order))
        previous = z
        x = z.result.x
        check(nested(x, public.problem.n).all())
        achieved = sum(t.amount(x, public.problem.widths) for t in private)
        observed = sum(
            (private[u].amount(x, public.problem.widths) for u in asked), np.zeros(3, "i8")
        )
        check(np.array_equal(observed, z.result.gain))
        p, q = RATIOS.get(name, (1, 1))
        check(p * ref.total <= q * int(achieved.sum()) and int(achieved.sum()) <= ref.total)
        if p == q:
            check(np.array_equal(x, ref.x))
        if name in ("middle", "score", "same_score"):
            check(z.result.same(ref))
        yield dict(
            start=x,
            gain=achieved,
            known=z.result.gain,
            order=pack(z.order),
            tests=z.conditions,
            integrations=z.integrations,
            peak=z.maximum,
            violation=z.violation,
            tokens=int(fee[asked].sum()),
            asked=len(asked),
            question=i,
            full=fee.sum(),
        )


def matrix(values):
    return {k: np.asarray([v[k] for v in values]) for k in values[0]}


def save(checking, path, numbers):
    if checking:
        old = arrays(path)
        check(
            set(old) == set(numbers) and all(np.array_equal(old[k], v) for k, v in numbers.items())
        )
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **numbers)
        save(True, path, numbers)


def run(verify):
    if verify:
        check_seals("VETO-VIEWS")
    out = []
    timing = []
    for book, j, times, batch in source():
        for i, args in enumerate(batch):
            out.append(matrix(list(tracks(*args, times, i))))
        timing.append(dict(book=book, **{k: v for k, v in zip(MODES, times, strict=True)}))
        print("verified", j + 1, book, round(times.sum(), 3))
    v = matrix(out)
    v["books"] = np.array([r["book"] for r in timing])
    v["methods"] = np.array(MODES)
    save(verify, PATH, v)
    if not verify:
        check(not (RESULTS / "veto_clock.csv").exists())
        write("veto_clock", timing)
    else:
        actual = records("veto_clock")
        check([int(t["book"]) for t in actual] == v["books"].tolist())
        check(all(float(x[k]) > 0 for x in actual for k in MODES))


def load():
    check_seals("VETO-VIEWS", "VETO-VIEWS-CODE", "VETO-CORE")
    v = arrays(PATH)
    check(v["methods"].tolist() == list(MODES) and v["start"].shape == (1800, len(MODES), 3))
    check((v["question"] == np.arange(1800)[:, None] % 30).all())
    return v


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    run(sys.argv[1] == "verify")
