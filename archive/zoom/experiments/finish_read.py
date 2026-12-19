"""Price a deeper novel view from the purchased part of the 512-address list."""

import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.data import CACHE, RESULTS
from src.finish import NAMES, capture, predict, purchase
from src.race_review import update
from src.reading_budget import log_wait
from src.review_spend import DEPTH

from .common import write
from .finish_inputs import Fresh, count_model, fit, read
from .hop_data import titles
from .race_data import HOME, Volume
from .race_panel import display
from .turn_cache import saved

FOLDER = CACHE / "turns"
TEST = tuple(j for j in titles("test") if j != 37)
POST = "survival-2"
GATE = "ridge_distribution"
CHOICE = "buy4/" + GATE + "-one"
COLUMNS = [0, 1, 3]


def orders(j, book):
    if j in TEST or j == 16:
        phase = "pilot" if j == 16 else "test"
        data = pd.read_csv(RESULTS / f"race_live_{phase}_cases.csv")
        a = data[(data.book == j) & (data.method == CHOICE)].sort_values("index")
        assert list(a["index"]) == list(range(book.n)) and np.array_equal(a.width, a["first"])
        return a.width.to_numpy()
    if j not in titles("val"):
        raise ValueError("Unexpected title")
    # Apply the same frozen policy to the other development titles.
    from src.review_policy import Models, Panel
    from src.review_spend import BLOCK, order

    with np.load(HOME / f"{POST}-scores-{j}.npz") as f:
        assert np.array_equal(f["ids"], book.selected)
        tokens = f["tokens"]
    item = Panel(
        initial(book),
        book.words[book.ids],
        book.sel,
        tokens,
        np.array([len(q.split()) for q in book.x["questions"]]),
    )
    u = Models.load(HOME, (GATE,)).response(GATE, 0, *item.inputs(0))
    paid = []
    for start in range(0, book.n, BLOCK):
        b = slice(start, start + BLOCK)
        price = item.fee[b]
        paid.extend(DEPTH[order(u[b], price, int(price[:, -1].sum() // 4)).choice])
    return np.array(paid)


def initial(book):
    correction = np.load(HOME / f"correct-integral-7-{book.j}.npy")
    return book.prior.astype("d") + correction.astype("d")


def outputs(book, widths, fresh):
    if widths.shape != (book.n,) or not np.isin(widths, DEPTH).all():
        raise ValueError("Unpriced observations")
    if book.j == 16 or book.j in TEST:
        addresses, shown = saved(book.j)
        ids, raw, z, new = fresh.prices(book, widths)
        assert np.array_equal(addresses, ids)
        delivered = shown["cap4", "nested"]
    else:
        z = initial(book)
        ids, raw, new = book.ids, book.prior, 0
        with np.load(HOME / f"updates-{POST}-{book.j}.npz") as u:
            for w in np.unique(widths):
                if w > 0:
                    rows = widths == w
                    reply = u[f"tree_{w}"][rows]
                    z[rows] = update(z[rows], book.sel[rows, :w], reply)
        delivered = None
    fees = book.words[ids]
    inferred = display(z - 0.5 * log_wait(fees, 1024.0), fees, "nested")
    if delivered is None:
        delivered = inferred
    return ids, raw, z, delivered, (delivered != inferred).any(axis=(1, 2)), new


def path(j):
    return FOLDER / f"finish-{j}.npz"


def prepare(part):
    a = clock()
    model = count_model()
    b = clock()
    fresh = Fresh()
    tables = []
    for j in list(titles("val")) if part == "val" else list(TEST):
        before = clock()
        v = Volume(j)
        widths = orders(j, v)
        ids, raw, z, mask, changed, new = outputs(v, widths, fresh)
        start = clock()
        law = read(model, v.x["questions"], raw)
        middle = clock()
        q = predict(z, law, mask)
        stop = clock()
        data = dict(
            ids=ids,
            logits=z,
            raw=raw,
            mask=mask,
            widths=widths,
            counts=law,
            changed=changed,
            **{name: q.values(name) for name in NAMES},
            site=q.site,
        )
        FOLDER.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path(j), **data)
        tables.append(
            dict(
                book=j,
                n=v.n,
                reviews=int(widths.sum()),
                drift=int(changed.sum()),
                new=new,
                source=start - before,
                model=b - a,
                count=middle - start,
                field=stop - middle,
                extra=stop - start,
                mean=widths.mean(),
            )
        )
        print(j, v.n, changed.sum(), round(stop - before, 3), flush=True)
    write(f"finish_{part}_meter", tables)


def validation():
    prior = pd.concat([pd.read_csv(RESULTS / f"brief_book{j}_items.csv") for j in range(4, 7)])
    data = prior[prior.role == "brief"].copy().sort_values(["book", "index", "level"])
    keys = data[data.level == 0].reset_index(drop=True)
    assert len(keys) == 228 and len(set(keys.item)) == len(keys)
    signals = {k: [] for k in NAMES}
    for j, g in keys.groupby("book"):
        with np.load(path(j)) as v:
            for name in signals:
                signals[name].append(v[name][g["index"].to_numpy()])
    x = {name: np.concatenate(v)[:, COLUMNS] for name, v in signals.items()}
    y = {
        name: data[name].to_numpy().reshape(len(keys), 4)[:, COLUMNS]
        for name in ("f1", "joint", "complete", "fraction", "tokens", "em")
    }
    assert np.array_equal(
        keys.item.to_numpy()[:, None].repeat(4, 1), data.item.to_numpy().reshape(len(keys), 4)
    )
    acquired = y["complete"][:, -1] - y["complete"][:, 0]
    assert acquired.sum() == 38
    rows = []
    ratings = []
    idx = np.arange(len(keys))

    def test(name, option, choice):
        gathered = {k: v[idx, choice].mean() for k, v in y.items()}
        count = np.bincount(choice, minlength=3)
        rows.append(
            dict(
                method=name,
                option=option,
                short=count[0],
                middle=count[1],
                long=count[2],
                recovered=int(y["complete"][idx, choice].sum() - y["complete"][:, 0].sum()),
                **gathered,
            )
        )

    for n, label in enumerate(["256", "512", "1536"]):
        test("fixed", label, np.full(len(keys), n, "i"))
    for name in [*x, *y.keys()]:
        if name == "tokens" or name == "em":
            continue
        oracle = name in y
        z = y[name] if oracle else x[name]
        diff = z[:, -1] - z[:, 0]
        if not oracle:
            from scipy.stats import rankdata

            p, q = int(acquired.sum()), len(diff) - int(acquired.sum())
            auc = (rankdata(diff)[acquired.astype(bool)].sum() - p * (p + 1) / 2) / (p * q)
            ratings.append(
                dict(
                    method=name,
                    auc=auc,
                    mean=diff.mean(),
                    frequency=acquired.mean(),
                    brier=((diff - acquired) ** 2).mean(),
                    largest=diff.max(),
                )
            )
        label = "oracle_" + name if oracle else name
        for k in (19, 38, 57, 76, 114, 152):
            test(label, f"top{k}", capture(diff, k).astype(int) * 2)
        choices = np.zeros(len(idx), "i")
        for group in keys.groupby("book").indices.values():
            choices[group] = purchase(z[group], y["tokens"][group])
        test(label, "priced", choices)

    write("finish_old_capture", rows)
    write("finish_old_forecast", ratings)
    o = pd.DataFrame(rows)
    print(pd.DataFrame(ratings).round(4).to_string(index=False))
    print(
        o[o.option.isin(["top57", "priced", "256", "512", "1536"])].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    for part in sys.argv[1:]:
        if part == "fit":
            fit()
        elif part in ("val", "test"):
            prepare(part)
        elif part == "diagnostic":
            validation()
        else:
            raise ValueError("Choose val, test or diagnostic")
