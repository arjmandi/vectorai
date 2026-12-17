"""Use the same reader on single negation moves and swaps of places."""

import sys
from collections import Counter
from time import perf_counter as clock

import numpy as np

from src.freesia import MAX_NEW
from src.freesia_book import identity, validate
from src.freesia_pairs import PEOPLE, TYPES, cases, parse
from src.guten import WIDTHS, check
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import score, tokens, write
from .freesia_read import HOME
from .magnolia_inputs import tokenizer
from .rooted_data import tab

SEED = 732051
DRAWS = 10000
FILE = HOME / "controlled.npz"


def inputs(t):
    rows = []
    checks = []
    for pair in cases():
        seq = [tuple(t.encode(row.request(), add_special_tokens=False).ids + [1]) for row in pair]
        check(seq[0] != seq[1] and all(min(x[:-1]) >= 2 for x in seq))
        rows.extend(seq)
        checks.extend(pair)
    check(len(rows) == 1728 and len(set(rows)) == len(rows))
    return rows, checks


def test(net, rows):
    from .freesia_speed import run

    start = clock()
    answers, charges = run(net, rows, 96)
    finish = clock()
    data = np.full((len(answers), MAX_NEW), -1, "i")
    for j, z in enumerate(answers):
        data[j, : len(z)] = z
    lengths, capped = validate(data)
    signatures = np.array(list(map(identity, rows)), dtype="S64")
    tmp = FILE.with_suffix(".stage.npz")
    np.savez_compressed(tmp, ids=signatures, answers=data)
    tmp.replace(FILE)
    return dict(
        answers=len(rows),
        pairs=len(rows) // 2,
        prompts=sum(map(len, rows)),
        unknown=sum(x.count(2) for x in rows),
        maximum=max(map(len, rows)),
        tokens=int(lengths.sum()),
        capped=int(capped.sum()),
        batches=len(charges),
        padding=sum(x["padded"] for x in charges),
        margin=min(x["min_gap"] for x in charges),
        seconds=finish - start,
        sha=digest(FILE),
    )


def grade(t, rows, checks):
    (record,) = tab("freesia_paired_record")
    check(digest(FILE) == record["sha"])
    with np.load(FILE) as z:
        check(z["ids"].tolist() == [identity(x).encode() for x in rows])
        data = z["answers"]
    counts, capped = validate(data)
    out = {}
    for i in range(0, len(data), 2):
        a, b = checks[i : i + 2]
        check(a.question == b.question and a.target != b.target and a.passage != b.passage)
        key = a.kind, a.level, a.group
        c = out.setdefault(key, Counter())
        guesses = []
        norm = []
        em = []
        f1 = []
        for j, item in enumerate((a, b), i):
            guess = t.decode(data[j, : counts[j]].tolist(), skip_special_tokens=True)
            match, rate = score(guess, [item.target])
            norm.append(tokens(guess))
            guesses.append(guess)
            em.append(int(bool(norm[-1]) and match))
            f1.append(rate)
            check(match == int(norm[-1] == tokens(item.target)))
        c.update(
            dict(
                pairs=1,
                exact=sum(em),
                both=int(all(em)),
                one=int(sum(em) == 1),
                neither=int(not any(em)),
                same=int(norm[0] == norm[1]),
                raw_same=int(guesses[0] == guesses[1]),
                reversed=int(norm[0] == tokens(b.target) and norm[1] == tokens(a.target)),
                parser=int(
                    parse(a.question, a.passage) == a.target
                    and parse(b.question, b.passage) == b.target
                ),
                empty=sum(not s for s in norm),
                capped=int(capped[i : i + 2].sum()),
                f1=sum(f1),
            )
        )
    stats = []
    for (kind, level, group), v in out.items():
        check(v["pairs"] == v["parser"] == 6 and v["both"] + v["same"] <= v["pairs"])
        stats.append(dict(kind=kind, width=WIDTHS[level], group=group, **v))
    return stats


def report(rows):
    draw = np.random.default_rng(SEED).multinomial(12, np.full(12, 1 / 12), DRAWS)
    result = []
    for kind in (*TYPES, "all"):
        prev = None
        for width in WIDTHS:
            by = [v for v in rows if v["width"] == width and (kind == "all" or v["kind"] == kind)]
            v = Counter()
            for r in by:
                v.update({k: w for k, w in r.items() if k not in ("kind", "width", "group")})
            check(v["pairs"] == (288 if kind == "all" else 72))
            point = np.array(
                [sum(r["both"] for r in by if r["group"] == j) for j in range(len(PEOPLE))]
            )
            values = draw @ point * 100 / v["pairs"]
            lo, hi = np.quantile(values, [0.025, 0.975])
            if prev is None:
                prev = point
            change = draw @ (point - prev) * 100 / v["pairs"]
            lft, rgt = np.quantile(change, [0.025, 0.975])
            result.append(
                dict(
                    kind=kind,
                    width=width,
                    **v,
                    success=100 * v["both"] / v["pairs"],
                    lo=lo,
                    hi=hi,
                    ordinary=50 * v["exact"] / v["pairs"],
                    mean=50 * v["f1"] / v["pairs"],
                    change=100 * (point - prev).sum() / v["pairs"],
                    change_lo=lft,
                    change_hi=rgt,
                    draws=DRAWS,
                    seed=SEED,
                )
            )
            prev = point
    return result


def main(action):
    check_seals(
        "FREESIA-PAIRS-PLAN",
        "FREESIA-PAIRS-CODE",
        "FREESIA-PLAN",
        "FREESIA-RECORD",
        "FREESIA-PROBE-CODE",
        "FREESIA-DEVICE",
        "FREESIA-SCHEDULE",
        "FREESIA-READ-CODE",
        "MAGNOLIA-INPUT-CODE",
        "MAGNOLIA-DEVICE",
    )
    t = tokenizer()
    rows, checks = inputs(t)
    if action == "export":
        from .freesia_probe import load

        result = test(load(), rows)
        write("freesia_paired_record", [result])
        print(result, flush=True)
    stats = grade(t, rows, checks)
    for name, val in (("paired_groups", stats), ("paired_results", report(stats))):
        tag = "freesia_" + name
        if action == "export":
            write(tag, val)
        check(tab(tag) == [{k: str(v) for k, v in x.items()} for x in val])
    print("verified", action, len(rows), len(stats))


if __name__ == "__main__":
    main(sys.argv[1])
