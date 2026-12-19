"""Audit what a label-only change does to the exact same GutenQA predictions."""

import sys

import numpy as np

from src.guten_audit import CHECKSUMS, ensure, locate, open_release, sha
from src.guten_audit import CUTS as OLD
from src.guten_labels import (
    CONTRACTS,
    CUTS,
    RULES,
    candidates,
    discounted,
    get_ranks,
    inspect,
    label_stats,
    maximize,
    table_checks,
)
from src.scope_pair import lock, save

from .guten_audit import FILES, OUT, RANKING
from .guten_audit import save as emit
from .guten_control_grade import ARMS, TAGS, contrasts, layers, read

FILE = OUT / "guten_labels_panels.npz"
PINS = ("GUTEN-LABELS-PLAN", "GUTEN-LABELS-CODE", "GUTEN-CONTROLS-READ", "GUTEN-CONTROLS-GRADE")
NAMES = [a + "__" + s for a in ARMS for s in TAGS] + ["bm25", "dense"]


def original():
    ensure(sha(RANKING) == CHECKSUMS["guten_ranks"])
    with np.load(OUT / "guten_controls_ranks.npz", allow_pickle=False) as z:
        books = z["order"]
        names = z["names"].tolist()
        ids = layers(books, names, z["ranks"])
    ensure(names == NAMES[:-2])
    with np.load(RANKING, allow_pickle=False) as z:
        j = [z["methods"].tolist().index(k) for k in NAMES[-2:]]
        ensure(np.array_equal(books, z["order"]))
        both = np.concatenate((ids, z["ranks"][:, :, j]), axis=2)
    ensure(both.shape == (100, 30, 42, 20))
    return books, both


def study(passages, questions, ranks, scorer):
    exact, _ = locate(passages, questions)
    orig = np.array([int(r["Chunk ID"]) for r in questions])
    truth = [r["Chunk Must Contain"] for r in questions]
    num, den = candidates(passages, truth)
    maxima = maximize(num, den)
    count = inspect(passages, truth, orig, num, den, maxima, scorer)
    summary = label_stats(exact, orig, num, maxima)
    result = get_ranks(ranks, exact, orig, maxima)
    size = np.array([len(t.split()) for t in passages])
    costs = np.stack([size[ranks[:, :, :k]].sum((0, 2)) for k in CUTS])
    return dict(rank=result, words=costs, checks=np.int32(count), **summary)


def capture(mode):
    from rouge_score.rouge_scorer import RougeScorer

    cases = []
    books, ranks = original()
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    for i, (book, passages, questions) in enumerate(open_release(FILES)):
        ensure(book == books[i])
        cases.append(study(passages, questions, ranks[i], scorer))
        if (i + 1) % 10 == 0:
            print("books", i + 1, flush=True)
    data = {k: np.stack([item[k] for item in cases]) for k in cases[0]}
    data["books"] = books
    validate(data)
    save(FILE, data, mode)


def validate(a):
    ensure(a["rank"].shape == (100, len(CONTRACTS), 3, 30, len(NAMES)))
    ensure(a["rank"].dtype == np.uint8 and a["rank"].max() <= 20)
    ensure(a["checks"].shape == (100,) and a["checks"].min() >= 30)
    ensure(
        a["words"].shape == (100, len(CUTS), len(NAMES)) and (np.diff(a["words"], axis=1) > 0).all()
    )
    ensure(a["present"].shape == (100, 30) and a["present"].sum() == 2474)
    for field in (
        "winner_exact",
        "winner_origin",
        "any_origin",
        "tied",
        "all_disjoint",
        "best_zero",
    ):
        ensure(a[field].shape == (100, len(RULES), 30) and a[field].dtype == bool)
    ensure(not np.any(a["winner_exact"] & a["all_disjoint"]))
    ensure(not np.any(a["winner_origin"] & ~a["any_origin"]))
    ensure(not np.any(a["winner_exact"] & ~a["present"][:, None]))
    rank = a["rank"]
    absent = ~a["present"][:, None, None, :, None]
    ensure(np.array_equal(rank[:, 6:], np.where(absent, rank[:, 2:6], rank[:, :1])))
    earlier = {(int(r["book"]), r["method"], int(r["k"])): r for r in read("books")}
    ensure(len(earlier) == 20000 and sorted(a["books"]) == list(range(100)))
    for k in OLD:
        n = discounted(rank[:, 0, 0], k)[0].sum(axis=1)
        for i, b in enumerate(a["books"]):
            for j, name in enumerate(NAMES[:-2]):
                row = earlier.pop((b, name, k))
                ensure(
                    int(row["hits"]) == n[i, j]
                    and int(row["words"]) == a["words"][i, CUTS.index(k), j]
                )
    ensure(not earlier)


def tally(a):
    stats = []
    for j, key in enumerate(RULES):
        for part, select in (
            ("all", np.ones_like(a["present"])),
            ("available", a["present"]),
            ("absent", ~a["present"]),
        ):
            cols = {
                k: int(a[k][:, j][select].sum())
                for k in (
                    "winner_exact",
                    "winner_origin",
                    "any_origin",
                    "tied",
                    "all_disjoint",
                    "best_zero",
                )
            }
            stats.append(dict(rule=key, part=part, questions=int(select.sum()), **cols))
    return stats


def comparisons():
    return [c for c in contrasts() if c[0] in ("original__all", "original__initial")]


def evaluate(a):
    """Match earlier 10,000 paired within-book question blocks and all earlier selection rules."""
    prior = {(r["method"], r["against"], int(r["k"])): r for r in read("comparisons")}
    seed = 120301
    boot = (
        np.random.default_rng(seed).multinomial(100, np.full(100, 0.01), size=10000).astype(float)
    )
    total, effects = [], []
    queries = a["present"]
    for i, key in enumerate(CONTRACTS):
        for j, k in enumerate(CUTS):
            base = discounted(a["rank"][:, 0, 0], k)[0]
            y, dcg = discounted(a["rank"][:, i, 0], k)
            high = discounted(a["rank"][:, i, 1], k)[0]
            low = discounted(a["rank"][:, i, 2], k)[0]
            ensure((~low | y).all() and (~y | high).all() and not base[~queries].any())
            n = y.sum(axis=1)
            totals = n.sum(axis=0)
            for m, name in enumerate(NAMES):
                hit = y[:, :, m]
                old = base[:, :, m]
                new = int((hit & ~old).sum())
                gone = int((~hit & old).sum())
                ensure(int(hit.sum()) == int(old.sum()) + new - gone)
                if key.startswith("fill_"):
                    ensure(gone == 0 and new == int(hit[~queries].sum()))
                total.append(
                    dict(
                        contract=key,
                        k=k,
                        method=name,
                        n=3000,
                        hits=int(totals[m]),
                        recall_pct=totals[m] / 30,
                        dcg_pct=dcg[:, :, m].sum() / 30,
                        mean_words=a["words"][:, j, m].sum() / 3000,
                        tie_low=int(low[:, :, m].sum()),
                        tie_high=int(high[:, :, m].sum()),
                        found_on_absent=int(hit[~queries].sum()),
                        new=new,
                        lost=gone,
                        delta_literal=(new - gone) / 30,
                    )
                )
            draws = boot @ n
            for primary, group, alts in comparisons():
                lft = NAMES.index(primary)
                options = np.asarray([NAMES.index(z) for z in alts])
                win = options[totals[options].argmax()]
                mine, other = y[:, :, lft], y[:, :, win]
                gains = int((mine & ~other).sum())
                losses = int((other & ~mine).sum())
                dif = (draws[:, lft] - draws[:, options].max(axis=1)) * (100 / 3000)
                lo, hi, adjlo, adjhi = np.quantile(dif, [0.025, 0.975, 0.0125, 0.9875])
                row = dict(
                    method=primary,
                    against=group,
                    k=k,
                    n=3000,
                    rivals=len(alts),
                    best=NAMES[win],
                    mine=int(totals[lft]),
                    other=int(totals[win]),
                    gains=gains,
                    losses=losses,
                    delta=(gains - losses) / 30,
                    lo=lo,
                    hi=hi,
                    lower_two=adjlo,
                    upper_two=adjhi,
                    draws=len(boot),
                    seed=seed,
                )
                if key == "literal" and k in OLD:
                    check = prior[primary, group, k]
                    ensure(
                        all(
                            str(v) == check[z]
                            if isinstance(v, str)
                            else abs(v - float(check[z])) < 1e-8
                            for z, v in row.items()
                        )
                    )
                effects.append(dict(contract=key, **row))
    return dict(totals=total, paired=effects)


def run(stage, mode):
    ensure(mode in ("export", "verify", "replay") and stage in ("capture", "report"))
    lock(*PINS)
    if stage == "capture":
        ensure(mode != "replay")
        return capture(mode)
    lock("GUTEN-LABELS-PANELS")
    if mode != "export":
        lock("GUTEN-LABELS-RESULTS")
    with np.load(FILE, allow_pickle=False) as z:
        a = dict(z)
    validate(a)
    for key, rows in dict(targets=tally(a), checks=table_checks(), **evaluate(a)).items():
        emit("guten_labels_" + key, rows, "verify" if mode == "replay" else mode)
    print("independent comparisons", int(a["checks"].sum()), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
