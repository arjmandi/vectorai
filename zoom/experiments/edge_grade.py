"""Separate identical observations from two alternative interpretations of the labels."""

from collections import Counter
from time import perf_counter

import numpy as np
from scipy.special import expit

from src.data import RESULTS
from src.edge_data import (
    VERSIONS,
    Article,
    codes,
    flatten,
    gold,
    items,
    seen,
    training_facts,
)
from src.edge_decide import choose, matches, ratio
from src.edge_features import FAMILIES, FLOOR, make
from src.edge_law import SCALE, Panel, quantize
from src.edge_measure import Inventory, breaches, contrasts

from .common import write
from .edge_fit import addresses, frozen, infer, margins
from .edge_write import require


def inspect(split):
    a, b = [items(split, k) for k in VERSIONS]
    counters = Counter()
    if len({q["title"] for q in a}) != len(a):
        raise ValueError("Check title duplication")
    for x, y in zip(a, b, strict=True):
        doc = Article.from_record(x)
        counters["articles"] += 1
        counters["different"] += int(doc != Article.from_record(y))
        for group in doc.entities:
            counters["entities"] += 1
            counters["no_mentions"] += int(not group)
            for m in group:
                counters["mentions"] += 1
                counters["mismatch"] += int(m.name != doc.literal(m))
        g, h = gold(x), gold(y)
        counters["original"] += len(g)
        counters["expanded"] += len(h)
        counters["duplicates_original"] += len(x["labels"]) - len(g)
        counters["duplicates_expanded"] += len(y["labels"]) - len(h)
        counters["removed"] += len(g - h)
        counters["added"] += len(h - g)
        counters["identical"] += int(g == h)
    if counters["different"] or counters["no_mentions"]:
        raise ValueError("Different source records")
    return dict(split=split, **counters)


def plan_test(version, docs, ptr, raw):
    plan, law = frozen(version)
    start = perf_counter()
    batch = make(docs, ptr, raw, law)
    a = perf_counter()
    panel = Panel(law, batch.sizes, batch.index)
    b = perf_counter()
    timings = dict(version=version, feature=a - start, prepare=b - a, slots=len(batch.index))
    q = {"sigmoid": quantize(expit(raw.ravel()[batch.index].astype("d")))}
    for family in FAMILIES:
        before = perf_counter()
        q[family] = infer(batch, version, family, plan["models"][family])
        timings[family] = perf_counter() - before
    np.savez_compressed(RESULTS / f"edge_{version}_test.npz", index=batch.index, **q)
    print("predict", timings, flush=True)
    return timings, dict(config=plan, panel=panel, index=batch.index, writers=q)


def seen_truth(docs, ptr, records, version):
    trained = training_facts(version)
    keep = []
    for doc, q, a in zip(docs, records, ptr[:-1], strict=True):
        hit = {(i, r, j) for i, r, j in gold(q) if seen(doc, i, r, j, trained)}
        keep.extend(int(a) * 96 + k for k in flatten(doc, hit))
    return np.asarray(keep, "l")


def required(inventory, law, selected):
    rev = inventory.reverse()
    mask = np.zeros((len(rev), 96), dtype=bool)
    mask.ravel()[selected] = True
    mask = law.expanded(mask, rev)
    return np.flatnonzero(mask)


def bound(version, law, inventory, subset):
    rev = inventory.reverse()
    truth = inventory.truth
    claims = required(inventory, law, truth)
    y = matches(claims, truth)
    panel = Panel(law, inventory.sizes, claims)
    values = panel.fields(quantize(y), [0, SCALE // 2, SCALE])
    best, _ = choose(values["field"], y, len(truth))
    panel.fields(quantize(y), [best.price])
    idx = claims[values["field"] > best.price]
    if breaches(idx, rev, law)["violations"]:
        raise ArithmeticError("Infeasible upper bound")
    required_errors = breaches(truth, rev, law)
    if panel.violations(y.astype("i")) != required_errors["violations"]:
        raise ArithmeticError("Transitive violation disagreement")
    correct = int(matches(subset, truth).sum())
    return dict(
        version=version,
        candidate_count=len(subset),
        reachable=correct,
        ceiling=ratio(2 * correct, correct + len(truth)),
        forced_absent=len(truth) - correct,
        closed_dropped=len(truth) - best.ok,
        closed_invented=best.n - best.ok,
        **required_errors,
        **best.summary(),
    )


def rules(version, law, inventory, selected):
    reverse = inventory.reverse()
    terms = codes()
    for source, v in (("labels", inventory.truth), ("predictions", selected)):
        pair, r = divmod(v, 96)
        for i, j in law.rules:
            a = pair[r == i]
            wanted = (a if j < 96 else reverse[a]) * 96 + j % 96
            missed = int((~np.isin(wanted, v)).sum())
            yield dict(
                version=version,
                set=source,
                role=terms[i],
                other=terms[j % 96],
                reverse=int(j >= 96),
                support=law.total[i],
                triggered=len(a),
                violated=missed,
            )


def squared(units, yes, full):
    p = units / SCALE
    missing = full - int(yes.sum())
    e = p - yes
    return dict(
        squared=float(e @ e + missing),
        expected_size=float(p.sum()),
        candidate_rows=len(units),
        missing=missing,
    )


def quality(version, model, inventory, alternate, raw):
    config, panel, index = model["config"], model["panel"], model["index"]
    prices = config["prices"]
    law = panel.law
    yes = matches(index, inventory.truth)
    rev = inventory.reverse()
    outputs, transfer, data, diagnostics, checks = [], [], {}, [], []
    issued = {}
    primary = config["against"]["main"]

    def grade(key, level, idx, price):
        part = dict(version=version, method=key, view=level, price=price)
        score, rows = inventory.evaluate(idx)
        other, _ = alternate.evaluate(idx)
        errors = breaches(idx, rev, law)
        if key.endswith((".upper", ".lower", ".field")) and errors["violations"]:
            raise ArithmeticError("Contradictory claims")
        outputs.append(dict(**part, **score, **errors))
        transfer.append(dict(**part, **other))
        if level == "chosen":
            data[key] = rows
            issued[key] = idx
            print(version, key, round(100 * score["f1"], 4), errors["violations"], flush=True)

    for name in ("released", "adjusted"):
        p = prices[name]["chosen"]
        grade(name, "chosen", np.flatnonzero(raw > np.float64(p)), p)
    seed = np.flatnonzero(raw > FLOOR)
    truth = matches(seed, inventory.truth)
    shift, _ = choose(raw.ravel()[seed].astype("d"), truth, len(inventory.truth), FLOOR, 1000.0)
    if shift.ok * (len(seed) + shift.total) <= shift.total * (shift.n + shift.total):
        raise ValueError("Cannot exclude a better cutoff below the seed floor")
    diagnostics.append(
        dict(
            version=version,
            method="adjusted",
            **shift.summary(),
            any_violations="",
            squared="",
            expected_size="",
            candidate_rows=len(seed),
            missing=shift.total - int(truth.sum()),
        )
    )
    for family, q in model["writers"].items():
        cuts = {0, SCALE // 2, SCALE}
        for name, levels in prices.items():
            if name.startswith(family + "."):
                cuts.update(levels.values())
        start = perf_counter()
        all_rates = panel.fields(q)
        seconds = perf_counter() - start
        verify = perf_counter()
        again = panel.fields(q, checks=sorted(cuts))
        for field in all_rates:
            np.testing.assert_array_equal(all_rates[field], again[field])
        checks.append(
            dict(
                version=version,
                family=family,
                cuts=len(cuts),
                active=panel.active,
                n=panel.n,
                copies=len(cuts) * panel.active,
                solve=seconds,
                verified=perf_counter() - verify,
            )
        )
        for field, rates in all_rates.items():
            label = family + "." + field
            violations = panel.violations(rates)
            if field != "direct" and violations:
                raise ArithmeticError("Invalid nested family")
            best, _ = choose(rates, yes, len(inventory.truth))
            diagnostics.append(
                dict(
                    version=version,
                    method=label,
                    **best.summary(),
                    any_violations=violations,
                    **squared(rates, yes, len(inventory.truth)),
                )
            )
            old = SCALE + 1
            for view in ("short", "chosen", "review"):
                p = prices[label][view]
                if not 0 <= p <= old:
                    raise ValueError("View order")
                grade(label, view, index[rates > p], p)
                old = p
    if tuple(sorted(data)) != tuple(sorted(prices)):
        raise ValueError("Missing selected views")
    pairs = contrasts(data, config["against"])
    info = list(rules(version, law, inventory, issued[primary]))
    np.savez_compressed(RESULTS / f"edge_{version}_paired.npz", **data)
    np.savez_compressed(RESULTS / f"edge_{version}_issued.npz", **issued)
    files = dict(
        test=outputs,
        sensitivity=transfer,
        diagnostic=diagnostics,
        verified=checks,
        effects=pairs,
        rules=info,
    )
    for key, records in files.items():
        write(f"edge_{version}_{key}", records)
    return bound(version, law, inventory, index)


def main():
    require()
    ptr, raw = margins("test")
    docs = [Article.from_record(q) for q in items("test")]
    timing, prediction = [], {}
    for version in VERSIONS:
        record, prediction[version] = plan_test(version, docs, ptr, raw)
        timing.append(record)
    write("edge_timing", timing)
    write("edge_sources", [inspect(split) for split in ("train", "dev", "test")])
    grades = {}
    for version in VERSIONS:
        data = items("test", version)
        truth = addresses(docs, data, ptr)
        known = seen_truth(docs, ptr, data, version)
        grades[version] = Inventory([len(d.entities) for d in docs], truth, known)
    bounds = []
    for k, version in enumerate(VERSIONS):
        bounds.append(
            quality(version, prediction[version], grades[version], grades[VERSIONS[1 - k]], raw)
        )
    write("edge_bounds", bounds)


if __name__ == "__main__":
    main()
