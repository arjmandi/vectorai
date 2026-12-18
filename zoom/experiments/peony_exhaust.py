"""Independent check of graph ceilings by expanding every literal position and every path."""

import sys
from itertools import product

import numpy as np

from src.data import key
from src.guten import check
from src.velocity_store import check_seals

from .camellia_check import answer_data
from .common import tokens, write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels
from .peony_source import books
from .rooted_data import tab


def overlap(words, ref):
    if not ref or not words:
        return 0.0
    # Deliberately use separate sorted lists rather than Counters.
    a, b = sorted(words), sorted(ref)
    i = j = n = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            n += 1
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return (2 * n) / (len(a) + len(b))


def enumerate_all(case, spans, ref):
    gold = tokens(ref)
    positions = []
    y = []
    x = []
    targets = [set(range(a, b)) for a, b, _ in spans]
    for nodes, values in zip(case.graph.levels, case.reply, strict=True):
        sets = [{j for a, b in coord for j in range(a, b)} for coord in nodes]
        success = [any(t <= s for t in targets) for s in sets]
        positions.append(sets)
        x.append(np.asarray(success, dtype="i"))
        y.append(np.asarray([overlap(tokens(a), gold) for a in values]))
    small, mid, large = positions
    paths = []
    for j, m in enumerate(mid):
        first = [i for i, s in enumerate(small) if s <= m]
        last = [k for k, end in enumerate(large) if m <= end]
        paths.extend((i, j, k) for i, k in product(first, last))
    route = np.array(paths)
    regs = case.graph.paths
    check(len(paths) > 0 and set(map(tuple, regs)) <= set(paths))

    def take(v, idx):
        return np.stack([a[k] for a, k in zip(v, idx.T, strict=True)], axis=1)

    h, f = take(x, route), take(y, route)
    old_h, old_f = take(x, regs).sum(1), take(y, regs).sum(1)
    best_f = np.array([v.max() for v in y])
    best_h = np.array([v.max() for v in x])
    u = h.sum(1)
    t = f.sum(1)
    keep = u == u.max()
    all_h = np.all(h == best_h, axis=1)
    all_f = np.all(f >= best_f - 1e-10, axis=1)
    debt = np.maximum(0, (f[:, :2] - f[:, 1:]).max(1))
    stable = debt <= 1e-10
    (i,) = np.nonzero((route == case.primary).all(1))[0]
    no_worse = (h >= h[i]).all(1) & (f >= f[i] - 1e-10).all(1)
    fh = f > f[i] + 1e-10
    hh = h > h[i]
    return dict(
        n=1,
        paths=len(route),
        free_f1=best_f.sum(),
        free_hits=best_h.sum(),
        primary_f1=t[i],
        primary_hits=u[i],
        existing_f1=old_f.max(),
        existing_hits=old_h.max(),
        existing_hit_f1=old_f[old_h == old_h.max()].max(),
        nested_f1=t.max(),
        nested_hits=u.max(),
        nested_hit_f1=t[keep].max(),
        stable=int(stable.any()),
        stable_all=int(np.any(stable & all_h)),
        stable_f1=t[stable].max(initial=0),
        stable_all_f1=t[stable & all_h].max(initial=0),
        all_hits=int(all_h.any()),
        all_peaks=int(all_f.any()),
        all_both=int((all_h & all_f).any()),
        worst_drop=debt.min(),
        worst_drop_all=debt[all_h].min() if all_h.any() else 0,
        dominates=int((no_worse & (fh | hh).any(1)).any()),
        better_f1_everywhere=int((no_worse & fh.all(1)).any()),
        better_hit_everywhere=int((no_worse & hh.all(1)).any()),
        strict_both_everywhere=int((fh & hh).all(1).any()),
    )


def main(action):
    check(action in ("export", "verify"))
    check_seals(
        "PEONY-PLAN",
        "PEONY-CORE",
        "PEONY-COUNTS",
        "PEONY-SOURCE-CODE",
        "PEONY-EXHAUST-CODE",
        "GUTEN-MATCH",
        "CAMELLIA-CODE",
        "FREESIA-GRADED",
    )
    refs = answer_data(catalog("test"))
    truth = labels("test")
    out = []
    for (m, _, items), rec in zip(books(), tab("peony_paths"), strict=True):
        book = int(rec["book"])
        check(int(m["book"]) == book)
        _, _, task = targets(m, truth)
        checks = []
        for case, s, (q, r) in zip(items, task.spans, sorted(refs[book]), strict=True):
            check(key(case.question) == q)
            checks.append(enumerate_all(case, s, r))
        errors = {k: abs(sum(o[k] for o in checks) - float(rec[k])) for k in checks[0]}
        check(max(errors.values()) < 1.0e-10)
        out.append(
            dict(
                book=book,
                questions=len(checks),
                paths=sum(o["paths"] for o in checks),
                maximum=max(o["paths"] for o in checks),
                tests=len(errors),
                error=max(errors.values()),
            )
        )
        print(len(out), book, out[-1]["paths"], out[-1]["error"], flush=True)
    tag = "peony_exhaust"
    if action == "export":
        write(tag, out)
    check(tab(tag) == [{k: str(v) for k, v in x.items()} for x in out])
    print("verified", action, sum(x["paths"] for x in out), sum(x["tests"] for x in out))


if __name__ == "__main__":
    main(sys.argv[1])
