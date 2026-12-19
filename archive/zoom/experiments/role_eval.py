"""Read all 26 policies from their sealed files, and only then compare to gold."""

import csv
from collections import defaultdict

import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.role_eval import agreement, ceiling, compare, fractional, measures
from src.role_grade import LAWS, MEASURE, PRIMARY, contrasts
from src.role_policy import CAPS, loss
from src.vertex_study import verify

from .common import write
from .role_orders import address, read
from .role_panel import get, labels, law, settings
from .role_views import rows


def anchors():
    verify("SWIFT_LIVE_OUTCOME.sha256", ("results/swift_live_test_books.csv",))
    tab = defaultdict(list)
    with (RESULTS / "swift_live_test_books.csv").open() as f:
        for r in csv.DictReader(f):
            if r["mode"] == "single" and r["subset"] == "primary" and int(r["book"]) != 37:
                tab[r["method"]].append(
                    dict(
                        work=int(r["book"]),
                        n=int(r["count"]),
                        **{k: float(r[k]) for k in (*MEASURE, "words")},
                    )
                )
    return {k: sorted(v, key=lambda r: r["work"]) for k, v in tab.items()}


def possible(meta, data):
    pools = meta.populations()
    count = meta.count
    hits = meta.hits
    cover = np.bitwise_count(np.bitwise_or.reduce(hits, axis=1))
    pairs = [("nominees", 512, cover)]
    for mode, caps in CAPS.items():
        charge = data["words"] if mode != "rank" else np.ones_like(data["words"])
        count_by_cap = ceiling(hits, charge, count, caps)
        for j, cap in enumerate(caps):
            pairs.append((mode, cap, count_by_cap[:, j]))
    result = []
    for mode, cap, n in pairs:
        for name, use in pools.items():
            summary, _ = measures(meta.title, use, dict(complete=n == count, fraction=n / count))
            result.append(
                dict(mode=mode, cap=cap, subset=name, hits=int((n == count)[use].sum()), **summary)
            )
    return result


def likelihood(data, meta, laws, tab):
    pools = meta.populations()
    report, math, limits = [], [], {}
    for name in LAWS:
        p = law(data, laws[name], name)
        ll = loss(p.w, meta.visible)
        for pop in ("unique", "multi_visible"):
            summary, by_work = measures(meta.title, pools[pop], dict(loss=ll))
            report.append(dict(law=name, subset=pop, **summary))
            if pop == "unique":
                tab[name] = by_work
        limits[name] = fractional(p.share + 0.5 * p.partial, data["words"], 1024)
        math.append(dict(law=name, **agreement(p, meta.visible)))
        print(name, math[-1], flush=True)
    return report, math, limits


def evaluate(orders, data, meta, tab, limits):
    outcomes, books, bounds = [], [], []
    pools = meta.populations()
    for r in orders:
        method = r["method"]
        for mode, bill in read(method, r["sha256"], data["words"]):
            observed = meta.measure(bill, data["words"], mode)
            for j, cap in enumerate(CAPS[mode]):
                scores = {k: v[:, j] for k, v in observed.items()}
                for pop in ("primary", "four", "one", "corrected", "all"):
                    use = pools[pop]
                    summary, by_work = measures(meta.title, use, scores)
                    counts = int(scores["complete"][use].sum())
                    outcomes.append(
                        dict(method=method, mode=mode, cap=cap, subset=pop, hits=counts, **summary)
                    )
                    if pop == "primary" and mode == "single":
                        tab[method] = by_work
                        books.extend(dict(method=method, **item) for item in by_work)
                        value = scores["p_full"] + 0.5 * scores["p_part"]
                        upper = limits[r["law"]]
                        if np.any(upper < value - 1e-10):
                            raise ArithmeticError("Display exceeded relaxed objective")
                        summary, _ = measures(
                            meta.title,
                            use,
                            dict(
                                attained=value,
                                bound=upper,
                                gap=upper - value,
                                brier=(scores["complete"] - scores["p_full"]) ** 2,
                            ),
                        )
                        bounds.append(dict(method=method, law=r["law"], **summary))
    return outcomes, books, bounds


def main():
    verify("ROLES-GRADE.sha256")
    verify("ROLES-ORDERS.sha256", ("results/role_orders.csv",))
    orders = rows("orders")
    chosen, laws = settings()
    if [r["method"] for r in orders] != [r["method"] for r in chosen]:
        raise ValueError("Check first seal")
    for r in orders:
        if digest(address(r["method"])) != r["sha256"]:
            raise ValueError("Changed order before evaluation")
    data = get("test")
    meta = labels(data, "test")
    tab = {}
    report, math, upper = likelihood(data, meta, laws, tab)
    outcomes, books, bounds = evaluate(orders, data, meta, tab, upper)
    paired = compare(contrasts(), tab)
    old = anchors()
    if set(tab) & set(old):
        raise ValueError("Verify control names")
    keys = [
        (a, b, m)
        for a in (PRIMARY, "roles_dynamic", "original_relative")
        for b in sorted(old)
        for m in MEASURE
    ]
    cross = compare(keys, dict(**tab, **old))
    for k, t in (
        ("loss", report),
        ("math", math),
        ("outcomes", outcomes),
        ("works", books),
        ("paired", paired),
        ("anchors", cross),
        ("upper", bounds),
        ("possible", possible(meta, data)),
    ):
        write("role_test_" + k, t)
        print(k, len(t), flush=True)


if __name__ == "__main__":
    main()
