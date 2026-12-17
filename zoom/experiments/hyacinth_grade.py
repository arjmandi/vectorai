"""Interpret previously sealed role and binary likelihoods. Replay from anonymous counts."""

import sys

import numpy as np

from src.freesia_book import identity, validate
from src.freesia_pairs import parse
from src.guten import WIDTHS, check
from src.hyacinth import PROBES, RECIPES, decisions, roles
from src.hyacinth_grade import GENERATED, METHODS, summarize
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import tokens, write
from .rooted_data import tab


def generated(t):
    from .freesia_pairs import FILE, inputs

    (r,) = tab("freesia_paired_record")
    sentences, spec = inputs(t)
    check(digest(FILE) == r["sha"])
    with np.load(FILE) as f:
        check(f["ids"].tolist() == [identity(x).encode() for x in sentences])
        y = f["answers"]
    counts, _ = validate(y)
    out = {}
    for i, r in enumerate(spec):
        # Retrieve independently generated answers to exactly the two role prompts.
        if r.kind != "place":
            txt = t.decode(y[i, : counts[i]].tolist(), skip_special_tokens=True)
            out[r.passage, r.kind] = (r.request(), tokens(txt), len(sentences[i]), int(counts[i]))
    check(len(out) == 1296)
    return out


def evaluate():
    from .hyacinth_read import read
    from .magnolia_inputs import tokenizer

    t = tokenizer()
    members, ids, x, y, v = read(t)
    stored = generated(t)
    evidence = []
    for row, pos, mat in zip(members, ids, v, strict=True):
        scores = decisions(mat)
        loc = roles(row.question, row.passage)
        check(loc is not None and (pos >= 0).all())
        a, b, _, _ = loc
        g = {}
        for kind, name in (("polar", "binary"), ("positive", "actor"), ("negative", "negated")):
            r = stored[row.passage, name]
            check(
                tuple(t.encode(r[0], add_special_tokens=False).ids + [1])
                == x[pos[PROBES.index(kind)]]
            )
            g[kind] = r

        def role(k, g=g, a=a, b=b):
            ans = g[k][1]
            return (int(ans == tokens(a)) - int(ans == tokens(b))) * (-1 if k == "negative" else 1)

        p = role("positive")
        q = role("negative")
        guess = {"greedy": g["polar"][1]}
        costs = {"greedy": (1, g["polar"][2], g["polar"][3], 0)}
        for k, r in RECIPES.items():
            z = [pos[PROBES.index(name)] for name in r]
            guess[k] = ["yes" if scores[k] > 0 else "no"]
            costs[k] = (
                len(z),
                sum(len(x[j]) for j in z),
                sum(len(item) for j in z for item in y[j]),
                0,
            )
        for k, ballot, queries in (
            ("who", p, ["positive"]),
            ("excluded", q, ["negative"]),
            ("vote", p + q, ["positive", "negative"]),
        ):
            fallback = int(ballot == 0)
            guess[k] = ["yes" if ballot > 0 else "no"] if ballot else guess["forced"]
            costs[k] = (
                len(queries) + fallback,
                sum(g[z][2] for z in queries) + fallback * costs["forced"][1],
                sum(g[z][3] for z in queries) + fallback * costs["forced"][2],
                fallback,
            )
        guess["parser"] = tokens(parse(row.question, row.passage))
        costs["parser"] = (0, 0, 0, 0)
        check(set(guess) == set(costs) == set(METHODS) and set(GENERATED) <= set(guess))
        evidence.append((row, guess, costs))
    out = []
    for k in METHODS:
        for i in range(12):
            tally = []
            for w in range(3):
                rows = sorted(
                    (r.action, r.version, r.target, guess[k], costs[k])
                    for r, guess, costs in evidence
                    if r.group == i and r.level == w
                )
                check([(t[0], t[1]) for t in rows] == [(u, b) for u in range(6) for b in (0, 1)])
                calls, prompt, labels, fallback = np.sum([r[4] for r in rows], axis=0)
                hit = np.array([v[3] == tokens(v[2]) for v in rows]).reshape(-1, 2)
                both = hit.all(axis=1)
                repeated = sum(a[3] == b[3] for a, b in zip(rows[::2], rows[1::2], strict=True))
                flipped = sum(
                    a[3] == tokens(b[2]) and b[3] == tokens(a[2])
                    for a, b in zip(rows[::2], rows[1::2], strict=True)
                )
                tally.append(
                    (
                        both,
                        dict(
                            method=k,
                            width=WIDTHS[w],
                            group=i,
                            pairs=6,
                            both=int(both.sum()),
                            correct=int(hit.sum()),
                            same=repeated,
                            one=int((hit.sum(1) == 1).sum()),
                            reversed=flipped,
                            yes=sum(v[3] == ["yes"] for v in rows),
                            calls=calls,
                            inputs=prompt,
                            labels=labels,
                            fallback=fallback,
                        ),
                    )
                )
            all_widths = int(np.stack([v for v, r in tally]).all(axis=0).sum())
            out.extend(dict(**r, all_three=all_widths) for v, r in tally)
    return out


def main(mode):
    check_seals(
        "HYACINTH-PLAN",
        "HYACINTH-CODE",
        "HYACINTH-GRADE-CODE",
        "HYACINTH-OBSERVED",
        "FREESIA-PAIRS-OUTPUT",
    )
    check(mode in ("export", "verify", "replay"))
    baseline = {
        (r["kind"], int(r["width"])): {k: int(r[k]) for k in ("both", "exact", "same", "pairs")}
        for r in tab("freesia_paired_results")
    }
    rows = evaluate() if mode != "replay" else tab("hyacinth_groups")
    summary, paired = summarize(rows, baseline)
    for name, group in (("groups", rows), ("summary", summary), ("paired", paired)):
        label = "hyacinth_" + name
        if mode == "export":
            write(label, group)
        for a, b in zip(tab(label), group, strict=True):
            check(a.keys() == b.keys())
            for k, v in b.items():
                check(
                    str(v) == a[k]
                    or (
                        isinstance(v, (float, np.floating))
                        and np.isclose(float(a[k]), v, rtol=1e-10, atol=1e-10)
                    )
                )
    print("verified", mode, len(rows), len(summary), len(paired))


if __name__ == "__main__":
    main(sys.argv[1])
