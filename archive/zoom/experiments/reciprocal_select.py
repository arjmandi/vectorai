"""Choose coupling and word prices on the eight development titles."""

from collections import defaultdict
from time import perf_counter

import numpy as np

from src.edge_data import digest
from src.reciprocal_data import KINDS, MIN_WORDS, K
from src.reciprocal_grade import Labels, answer
from src.reciprocal_view import (
    BASE,
    COUPLED,
    GOAL,
    MATCHED,
    PRICES,
    STRENGTH,
    Predictions,
)
from src.vertex_study import verify

from .common import write
from .reciprocal_read import check, stored
from .rooted_data import files, load, tab
from .volume_data import gold


def verify_model():
    check()
    for tag in ("COMPARE", "EQUATIONS", "SELECTION"):
        verify(f"RECIPROCAL-{tag}.sha256")


def panel(split):
    verify_model()
    if split not in ("val", "test"):
        raise ValueError("Check evaluation partition")
    verify(f"RECIPROCAL-{split.upper()}-READ.sha256")
    if split == "test":
        verify("RECIPROCAL-SELECTED.sha256")
    for (b, item), row in zip(files(split).items(), tab(f"reciprocal_{split}_read"), strict=True):
        if b != int(row["book"]) or digest(stored(b)) != row["sha256"]:
            raise ValueError("Check book identity")
        x = load(b, item)
        with np.load(stored(b), allow_pickle=False) as t:
            out = {k: t[k] for k in t.files}
        ids, count = out["ids"], out["count"]
        n, m = ids.shape
        words = np.array([len(p.split()) for p in x.docs])
        eligible = np.flatnonzero(words >= MIN_WORDS)
        if (
            n != len(x.qs)
            or n != int(row["n"])
            or m != len(eligible)
            or not np.all(np.sort(ids, axis=1) == eligible)
            or not np.array_equal(count, (x.cost >= MIN_WORDS).sum(1))
        ):
            raise ValueError("Incomplete eligible pool")
        for i in range(n):
            if not np.array_equal(ids[i, : count[i]], x.ids[i][x.cost[i] >= MIN_WORDS]):
                raise ArithmeticError("Wrong landmarks")
        for k in KINDS:
            width = m if k == "marginal" else K * (2 * m - K - 1)
            if out[k].shape != (n, width) or not np.isfinite(out[k]).all():
                raise ArithmeticError("Wrong number of observations")
        yield x, out


def evaluate(b, mode, values, active, four):
    records = []
    for (method, param), raw in values.items():
        score = np.array(raw)
        if score.shape != (len(active), 2):
            raise ArithmeticError("Missing validation requests")
        counts = []
        for mask in (active, four):
            if not np.any(mask):
                raise ValueError("No requests in group")
            counts.extend(score[mask].mean(0))
        c, f, u, v = counts
        records.append(
            dict(
                book=b,
                mode=mode,
                method=method,
                parameter=param,
                complete=c,
                fraction=f,
                four=u,
                coverage=v,
                utility=(c + 0.5 * f + u + 0.5 * v) / 2,
            )
        )
    return records


def collect(mode, chosen=None):
    if mode not in ("strength", "price"):
        raise ValueError("Invalid selection")
    result = []
    for x, observations in panel("val"):
        begin = perf_counter()
        book = Labels.from_edition(x, gold(x.book))
        values = defaultdict(list)
        for j in range(len(x.qs)):
            pred = Predictions(x, j, observations)
            if mode == "strength":
                for val in STRENGTH:
                    output, _ = pred.solve(dict.fromkeys(COUPLED, val))
                    for key in COUPLED:
                        show = output[key].rank(GOAL)
                        values[key, val].append(answer(book.support[j], book.need[j], show))
            else:
                output, _ = pred.solve(chosen)
                for key, view in output.items():
                    for price in PRICES:
                        selection, sizes = view.menu(book.words, price)
                        data = [answer(book.support[j], book.need[j], selection[:n]) for n in sizes]
                        values[key, price].append(np.mean(data, axis=0))
        result.extend(evaluate(x.book, mode, values, book.mapped, book.mapped & (book.need == 4)))
        print(mode, x.book, len(x.qs), round(perf_counter() - begin, 3), flush=True)
    return result


def select(out):
    by_key = defaultdict(list)
    for r in out:
        by_key[r["method"], r["parameter"]].append(r["utility"])
    if any(len(x) != 8 for x in by_key.values()):
        raise ValueError("Incomplete development split")
    models = sorted({k for k, _ in by_key})
    ans = {}
    for key in models:
        candidates = [p for k, p in by_key if k == key]
        ans[key] = min(candidates, key=lambda p: (-np.mean(by_key[key, p]), p))
    return ans


def main():
    menu = collect("strength")
    chosen = select(menu)
    chosen[MATCHED] = chosen["gradient"]
    print("chosen", chosen, flush=True)
    grid = collect("price", chosen)
    prices = select(grid)
    if set(prices) != set((*BASE, *COUPLED, MATCHED)):
        raise ArithmeticError("Wrong comparison")
    result = [dict(method=k, strength=chosen.get(k, 0.0), price=prices[k]) for k in sorted(prices)]
    print("prices", prices, flush=True)
    write("reciprocal_validation", menu + grid)
    write("reciprocal_selected", result)


if __name__ == "__main__":
    main()
