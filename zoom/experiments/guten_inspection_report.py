"""Reproduce the model decision, exact inspection prices, alternatives and uncertainty."""

import json
import sys
from dataclasses import dataclass

import numpy as np

from src.data import RESULTS
from src.guten import WIDTHS, check, nested
from src.guten_acquire import EXACT, MENU, NAMES, STANDARD
from src.guten_display import RATES
from src.guten_features import PREFIXES
from src.guten_price import choose, frontier, interval, price_draws
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog
from .guten_inspection_grade import path
from .guten_report import extract
from .guten_reveal import DECISION, read
from .guten_show import CHOICE
from .reader_replay import compare, records

REPS = 10000
SEED = 201218
OTHER = ("ins_cost", "ins_compare", "ins_mix", "ins_books", "ins_bound", "ins_limits")


def get(split):
    check_seals(
        "GUTEN-PRICE",
        "GUTEN-INSPECTION-REPORT-CODE",
        "GUTEN-" + split.upper() + "-INSPECTION-HITS",
        "GUTEN-SELECTION" if split == "val" else "GUTEN-TEST-REPORT",
    )
    v = read(split)
    with np.load(path(split)) as f:
        check(f.files == ["hits"])
        h = f["hits"]
    check(
        h.shape == v["starts"].shape and h.dtype == bool and not (h[..., :-1] & ~h[..., 1:]).any()
    )
    check(np.array_equal(h[:, :, : len(EXACT) : 2], h[:, :, 1 : len(EXACT) : 2]))
    check(h.shape[1] == 30)
    for i, (r, m) in enumerate(
        zip(records("guten_" + split + "_inspection_screens"), catalog(split), strict=True)
    ):
        check(
            r["book"] == m["book"]
            and int(r["widths"]) == h[i].size
            and nested(v["starts"][i], int(m["words"])).all()
        )
    return v, h


def selection(v, h):
    return choose(h[:, :, : len(EXACT) : 2], v["charge"][:, :, : len(EXACT) : 2, 0])


def summary(v, h, selected):
    n = int(np.prod(h.shape[:2]))
    raw = v["bill"].sum((0, 1, 2))
    unlimited = EXACT.index("choose_unbounded")
    for j, k in enumerate(EXACT):
        y = h[:, :, j]
        delta = y.astype(int) - h[:, :, unlimited]
        price = v["charge"][:, :, j]
        steps = v["rounds"][:, :, j]
        count = (v["ordered"][:, :, j] >= 0).sum(2)
        moved = v["starts"][:, :, j] != v["starts"][:, :, unlimited]
        change = v["over"][:, :, j // 2]
        credit = v["gain"][:, :, j].sum(2)
        check((credit <= v["gain"][:, :, unlimited].sum(2)).all())
        yield dict(
            method=k,
            selected=int(NAMES[j // 2] == selected),
            n=n,
            hits=y.sum(),
            average=y.mean(),
            short=y[:, :, 0].sum(),
            mid=y[:, :, 1].sum(),
            long=y[:, :, 2].sum(),
            changed=moved.any(2).sum(),
            changes=moved.sum(),
            wins=(delta > 0).sum(),
            losses=(delta < 0).sum(),
            altered_cases=(change > 0).sum(),
            capped=change.sum(),
            reads=count.sum(),
            mean=count.mean(),
            p50=np.median(count),
            p95=np.quantile(count, 0.95),
            peak=count.max(),
            all=(count == 32).sum(),
            times=steps.sum(),
            integrations=steps.sum() + n,
            mean_turns=steps.mean(),
            tokens=price[:, :, 0].sum(),
            calls=price[:, :, 1].sum(),
            fraction=price[:, :, 0].sum() / raw[0],
            max_turns=steps.max(),
            exact=n,
        )


@dataclass(frozen=True)
class Study:
    names: tuple
    starts: np.ndarray
    hits: np.ndarray
    tokens: np.ndarray
    reads: np.ndarray
    chosen: str
    large: str
    extra: np.ndarray

    @property
    def main(self):
        return "choose_" + self.chosen

    @property
    def prefix(self):
        return "prefix_" + self.chosen


def test_inputs(v, h, selected):
    e = extract("test")
    large = json.loads(CHOICE.read_bytes())["plan"]
    others = (*RATES, large)
    names = MENU + others
    check(len(set(names)) == len(names))
    order = [e.methods.index(k) for k in others]
    starts = np.concatenate((v["starts"], e.x[:, :, order]), axis=2)
    hits = np.concatenate((h, e.hits[:, :, order]), axis=2)
    check((hits <= e.possible[:, :, None, :]).all())
    q = e.needed.shape
    count = np.broadcast_to([0, *PREFIXES, 32], (*q, len(others)))
    prices = np.stack([v["bill"][:, :, :p, 0].sum(2) for p in (0, *PREFIXES, 32)], axis=2)
    tokens = np.concatenate((v["charge"][:, :, :, 0], prices), axis=2)
    reads = np.concatenate(((v["ordered"] >= 0).sum(3), count), axis=2)
    full = names.index("read32")
    check(np.array_equal(tokens[:, :, full], v["bill"][:, :, :, 0].sum(2)))
    receipt = {(r["book"], r["kind"]): int(r["tokens"]) for r in records("guten_joint")}
    extra = np.zeros((len(e.needed), len(names)), "i8")
    for j, m in enumerate(catalog("test")):
        check(tokens[j, :, full].sum() == receipt[m["book"], "reader"])
        extra[j, -1] = sum(receipt[m["book"], k] for k in ("modern", "cross", "whole"))
    return Study(names, starts, hits, tokens, reads, selected, large, extra)


def cost(a):
    for j, k in enumerate(a.names):
        h = a.hits[:, :, j]
        p = a.tokens[:, :, j]
        v = a.reads[:, :, j]
        yield dict(
            method=k,
            n=h.shape[0] * h.shape[1],
            short=h[:, :, 0].sum(),
            mid=h[:, :, 1].sum(),
            long=h[:, :, 2].sum(),
            hits=h.sum(),
            average=h.mean(),
            tokens=p.sum(),
            extra=a.extra[:, j].sum(),
            joint=p.sum() + a.extra[:, j].sum(),
            mean=p.mean(),
            reads=v.sum(),
            per_query=v.mean(),
            same_model=int(k in STANDARD),
            fixed=int(k in STANDARD + RATES),
        )


def by_book(a):
    for i, m in enumerate(catalog("test")):
        for j, k in enumerate(a.names):
            h = a.hits[i, :, j]
            yield dict(
                book=m["book"],
                method=k,
                n=len(h),
                hits=h.sum(),
                short=h[:, 0].sum(),
                mid=h[:, 1].sum(),
                long=h[:, 2].sum(),
                tokens=a.tokens[i, :, j].sum(),
                extra=a.extra[i, j],
                reads=a.reads[i, :, j].sum(),
            )


def analysis(a):
    i = a.names.index(a.main)
    n = a.hits.shape[0] * a.hits.shape[1]
    draws = price_draws(SEED, REPS, len(a.hits))
    prices = draws @ a.tokens.sum(1)
    grades = draws @ a.hits.sum((1, 3))
    rows = []
    for j, k in enumerate(a.names):
        different = a.starts[:, :, i] != a.starts[:, :, j]
        diff = a.hits[:, :, i].astype("i1") - a.hits[:, :, j]
        row = dict(
            method=a.main,
            against=k,
            n=n,
            changed=different.any(2).sum(),
            fixed=(diff > 0).sum(),
            spoiled=(diff < 0).sum(),
            ties=(diff.sum(2) == 0).sum(),
            better=(diff.sum(2) > 0).sum(),
            worse=(diff.sum(2) < 0).sum(),
        )
        row["books_better"] = (diff.sum((1, 2)) > 0).sum()
        row["books_worse"] = (diff.sum((1, 2)) < 0).sum()
        for w, t in enumerate(WIDTHS):
            z, lo, hi = interval((draws @ diff[:, :, w].sum(1)) / n)
            row.update({"delta" + str(t): z, "lo" + str(t): lo, "hi" + str(t): hi})
        mean, low, high = interval((grades[:, i] - grades[:, j]) / (3 * n))
        row.update(average=mean, low=low, high=high)
        if prices[0, j] and not a.extra[:, j].any():
            relative, q, r = interval(prices[:, i] / prices[:, j])
        else:
            relative = q = r = -1.0
        row.update(relative=relative, price_low=q, price_high=r)
        rows.append(row)
    mix = []
    for source in (a.main, a.prefix):
        j = a.names.index(source)
        for group, keys in (
            ("original", RATES),
            ("matched", STANDARD),
            ("union", STANDARD + RATES),
        ):
            idx = [a.names.index(k) for k in keys]
            opt, c, d, p = frontier(prices[:, idx], grades[:, idx], prices[:, j])
            gap, lo, hi = interval((grades[:, j] - opt) / (3 * n))
            expected = (1 - p[0]) * prices[0, idx[c[0]]] + p[0] * prices[0, idx[d[0]]]
            mix.append(
                dict(
                    method=source,
                    group=group,
                    policies=len(keys),
                    tokens=prices[0, j],
                    average=grades[0, j] / (3 * n),
                    first=keys[c[0]],
                    second=keys[d[0]],
                    share=p[0],
                    expected=expected,
                    best=opt[0] / (3 * n),
                    delta=gap,
                    low=lo,
                    high=hi,
                    win=int(lo > 0),
                    draws=REPS,
                    seed=SEED,
                )
            )
    check(mix[2]["best"] + 1e-14 >= max(mix[0]["best"], mix[1]["best"]))
    return rows, mix


def lower(v, a):
    j = a.names.index(a.main)
    k = a.names.index(a.prefix)
    n = a.names.index("read32")
    for i, m in enumerate(catalog("test")):
        q, p, g = a.tokens[i, :, j], a.tokens[i, :, k], a.tokens[i, :, n]
        f, b, z, w = v["bound"][i].T
        check(((f <= b) & (b <= q) & (b <= p) & (q <= g) & (p <= g)).all())
        yield dict(
            book=m["book"],
            questions=len(q),
            individual=q.sum(),
            prefix=p.sum(),
            full=g.sum(),
            forced=f.sum(),
            optimal=b.sum(),
            minimum_reads=(v["minimum"][i] >= 0).sum(),
            actual_reads=a.reads[i, :, j].sum(),
            same=(q == b).sum(),
            prefix_same=(p == b).sum(),
            faster=(q < p).sum(),
            slower=(q > p).sum(),
            forced_same=(f == b).sum(),
            nodes=z.sum(),
            branches=w.sum(),
            max_nodes=z.max(),
            max_gap=(q - b).max(),
        )


def limits(a, comp, mix, oracle):
    idx = {r["against"]: r for r in comp}

    def total(k):
        return sum(int(r[k]) for r in oracle)

    raw = idx["choose_unbounded"]
    first = idx["read32"]
    cheap = 2 * total("individual") <= total("full")
    robust = raw["low"] > -0.01
    fixed = first["low"] > -0.01
    ref = mix[2]
    check(ref["group"] == "union" and ref["method"] == a.main)
    return [
        dict(
            method=a.main,
            n=total("questions"),
            full=total("full"),
            tokens=total("individual"),
            prefix=total("prefix"),
            forced=total("forced"),
            optimal=total("optimal"),
            same=total("same"),
            fraction=total("individual") / total("full"),
            prefix_fraction=total("prefix") / total("full"),
            optimal_fraction=total("optimal") / total("full"),
            overhead=total("individual") / total("optimal") - 1,
            half=int(cheap),
            uncapped=raw["average"],
            uncapped_low=raw["low"],
            uncapped_high=raw["high"],
            original=first["average"],
            original_low=first["low"],
            original_high=first["high"],
            full_info=idx[a.large]["average"],
            unrestricted_pass=int(robust),
            original_pass=int(fixed),
            retained=int(cheap and robust),
            retained_both=int(cheap and robust and fixed),
            advantage=ref["delta"],
            low=ref["low"],
            high=ref["high"],
            mix_pass=ref["win"],
        )
    ]


def report(split, export=False):
    v, h = get(split)
    if split == "val":
        choice = selection(v, h)
        if export:
            with DECISION.open("x") as f:
                json.dump(choice, f, indent=2)
                f.write("\n")
        check(choice == json.loads(DECISION.read_bytes()))
    else:
        choice = json.loads(DECISION.read_bytes())
        check(choice == selection(*get("val")))
    print(split, choice)
    names = ["inspection"]
    tables = [list(summary(v, h, choice["cap"]))]
    if split == "test":
        a = test_inputs(v, h, choice["cap"])
        comp, mix = analysis(a)
        bound = list(lower(v, a))
        limit = limits(a, comp, mix, bound)
        print(limit)
        names += OTHER
        tables.extend((list(cost(a)), comp, mix, list(by_book(a)), bound, limit))
    for k, data in zip(names, tables, strict=True):
        name = "guten_" + split + "_" + k
        if export:
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, data)
        print(name, compare(records(name), data))


if __name__ == "__main__":
    check(len(sys.argv) == 3 and sys.argv[2] in ("verify", "export"))
    report(sys.argv[1], sys.argv[2] == "export")
