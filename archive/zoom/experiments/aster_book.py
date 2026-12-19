"""Measuring signed differences with an explicit perfect containment oracle."""

import sys
from collections import Counter, defaultdict

import numpy as np

from src.anemone import inside, valid
from src.anemone_many import Partial
from src.aster import Labels, answer, bits, maximal_negative, unresolved
from src.azalea_display import decode, policy_names
from src.azalea_scope import Guard
from src.gardenia_read import geometry
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .anemone_book import methods, physical
from .azalea_display import restore
from .azalea_inputs import HOME
from .common import write
from .guten_capture import load
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels
from .rooted_data import tab

FIXED = ("first", "short", "long", "random")
POLICIES = (*FIXED, "separate", "balanced", "worst")
SEED = 9055012
DRAWS = 10000


def words(r):
    return sum(b - a for a, b in r)


def issue(truth, x):
    return any(inside(y, x) for y in truth)


def compare(frames, known, spans, expected, shelf, seed):
    v = Labels.make(frames)

    def ask(x):
        return issue(spans, x)

    relevant = sorted({int(shelf.ptr.searchsorted(a, "right") - 1) for a, b in v.runs})
    pages = [tuple(shelf.ptr[i : i + 2].tolist()) for i in relevant]
    valid(all(any(inside(x, p) for p in pages) for x in v.runs))
    prior = tuple(ask(x) for x in known)
    spec = Partial.from_bits(known, prior)
    yes, no = v.known(spec)
    start = (yes, no)
    essential = unresolved(v.frames, yes, no)
    needed = tuple(v.runs[i] for i in bits(essential))
    policies = {}
    for method in POLICIES:
        outcome, probes = v.choose(method, ask, start, seed)
        valid(outcome == expected)
        valid(len(set(probes)) == len(probes) and not set(probes) & set(known))
        final = v.known(Partial.from_bits(known + probes, prior + tuple(ask(x) for x in probes)))
        valid(answer(v.frames, *final) == expected)
        if method != "separate":
            valid(set(probes) <= set(needed))
        policies[method] = probes
    # Clairvoyant costs below are calculated only after the actual policies.
    allowed = [x for x in v.runs if ask(x)]
    rejected = [x for x in v.runs if not ask(x)]
    limited = v.certificate(expected, allowed, rejected, start)
    exact = v.certificate(expected, spans, maximal_negative(pages, spans), start)
    valid(0 <= exact <= limited <= min(map(len, policies.values())) and len(needed) >= limited)
    data = dict(
        n=1,
        total_runs=len(v.runs),
        different=int(any(expected)),
        positive=sum(t == 1 for t in expected),
        negative=sum(t == -1 for t in expected),
        initial=len(known),
        initial_words=words(known),
        fixed=len(needed),
        fixed_words=words(needed),
        free=int(not essential),
        limited=limited,
        exact=exact,
    )
    for k, r in policies.items():
        data.update(
            {
                k: len(r),
                k + "_words": words(r),
                k + "_tight": int(len(r) == limited),
                k + "_positive": sum(ask(x) for x in r),
            }
        )
    return data


def visit(m, r, reference, record):
    chosen, policies = methods()
    names = policy_names(chosen)
    subset = {chosen}.union(*policies.values())
    paths = {(i, k): p for i, j, k, p in decode(restore(m, r), names) if k in subset}
    shelf, marks, task = targets(m, reference)
    z = geometry(shelf, Guard.from_shelf(shelf), load(m)[1])
    counts = defaultdict(Counter)
    maxima = defaultdict(Counter)
    for i, spans in enumerate(task.spans):
        truth = tuple((a, b) for a, b, p in spans)
        probes = tuple(map(tuple, z["intervals"][z["ptr"][i] : z["ptr"][i + 1]].tolist()))
        frames = {}
        hits = {}
        for name in sorted(subset):
            frames[name], hits[name] = physical(shelf, marks[i], truth, paths[i, name])
            valid(np.array_equal(hits[name], record[i, names.index(name)]))
        for alternative, stops in policies.items():
            pair = tuple(frames[chosen] + [frames[n][j] for j, n in enumerate(stops)])
            delta = tuple(hits[chosen][j] - hits[n][j] for j, n in enumerate(stops))
            for prior, known in (("none", ()), ("partial", probes)):
                key = (alternative, prior)
                data = compare(pair, known, truth, delta, shelf, SEED + int(m["book"]) * 30 + i)
                counts[key].update(data)
                for k in ("fixed", "limited", "exact", *POLICIES):
                    maxima[key]["max_" + k] = max(maxima[key]["max_" + k], data[k])
    return [
        dict(book=m["book"], method=a, prior=p, **v, **maxima[a, p]) for (a, p), v in counts.items()
    ]


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"], r["prior"]].append(r)
    p = np.random.default_rng(SEED).multinomial(60, np.full(60, 1 / 60), DRAWS)
    result = []
    checks = tab("anemone_summary")
    for (name, prior), records in groups.items():
        valid(len({r["book"] for r in records}) == len(records) == 60)

        def arr(k, records=records):
            return np.array([r[k] for r in records], dtype="f8")

        def total(k, arr=arr):
            return int(arr(k).sum())

        (earlier,) = (
            r
            for r in checks
            if r["method"] == name
            and r["model"] == "any"
            and r["grid"] == "1"
            and r["width"] == "mean"
        )
        valid(total("n") == 1800 and total("positive") - total("negative") == int(earlier["true"]))
        if prior == "partial":
            valid(total("initial") == 448940)
        for unit in ("queries", "words"):
            suffix = "" if unit == "queries" else "_words"
            setup = arr("initial" + suffix)
            first = arr("fixed" + suffix)
            orders = np.array([arr(k + suffix) for k in FIXED]).T
            index = orders.sum(0).argmin()
            best = orders.sum(0)[index]
            star = (p @ orders).min(1)
            for k in (*POLICIES, "fixed", *(["limited", "exact"] if not suffix else [])):
                work = arr(k + suffix)
                draws = p @ work
                full = (work + setup).sum()
                diff = star - draws
                limited = k in ("limited", "exact")
                result.append(
                    dict(
                        method=name,
                        prior=prior,
                        unit=unit,
                        policy=k,
                        questions=total("n"),
                        changed=total("different"),
                        free=total("free"),
                        initial=int(setup.sum()),
                        added=int(work.sum()),
                        total=int(full),
                        per_question=full / 1800,
                        necessary=int(first.sum()),
                        ratio=float((first + setup).sum() / full),
                        order=FIXED[index],
                        best=int(best),
                        saved=(best - work.sum()) / 1800,
                        lo=np.quantile(diff, 0.025) / 1800,
                        hi=np.quantile(diff, 0.975) / 1800,
                        restricted=total("limited") if not suffix else -1,
                        unrestricted=total("exact") if not suffix else -1,
                        attained=total(k + "_tight") if k in POLICIES and not suffix else -1,
                        maximum=int(arr("max_" + k).max()) if not suffix else -1,
                        oracle=int(limited),
                        draws=DRAWS,
                        seed=SEED,
                    )
                )
    return result


def main(action):
    check_seals(
        "ASTER-PLAN",
        "ASTER-CORE",
        "ASTER-CHECKS",
        "ASTER-REPORT",
        "ANEMONE-CORE",
        "ANEMONE-MANY",
        "ANEMONE-EFFECT",
        "ANEMONE-OUTPUT",
        "AZALEA-TEST-DISPLAYS",
        "AZALEA-GRADED",
        "AZALEA-RESULTS",
        "GUTEN-MATCH",
        "GARDENIA-READ-CODE",
        "GARDENIA-CHECK-CODE",
        "AZALEA-DISPLAY-CODE",
        "AZALEA-DECISION",
        "AZALEA-CORE",
        "AZALEA-SCOPE-CODE",
    )
    reference = labels("test")
    f = HOME / "test-scores.npz"
    valid(digest(f) == tab("azalea_test_record")[0]["sha"])
    with np.load(f) as z:
        books = z["books"]
        hits = z["hits"]
        valid(np.array_equal(z["names"], policy_names(methods()[0])))
    rows = []
    for j, (m, r) in enumerate(zip(catalog("test"), tab("azalea_test_displays"), strict=True)):
        valid(int(m["book"]) == int(books[j]))
        rows.extend(visit(m, r, reference, hits[j]))
        print(j + 1, m["book"], len(rows), flush=True)
    for name, y in (("books", rows), ("summary", aggregate(rows))):
        tag = "aster_" + name
        if action == "export":
            write(tag, y)
        valid(tab(tag) == [{k: str(v) for k, v in x.items()} for x in y])
    print("verified", len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
