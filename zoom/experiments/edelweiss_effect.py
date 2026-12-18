"""Measure how much changing the length schedule affects answers and preference limits."""

import sys

import numpy as np

from src.clover_compare import weights
from src.data import RESULTS
from src.edelweiss import integer, solve
from src.edelweiss_counts import LEVELS, PAIRS, RESPONSE, TALLY
from src.guten import check
from src.jonquil import DISPLAYS, PARTS, Inputs
from src.lavender import ADAPTERS
from src.lilac import structure
from src.lilac_grade import DRAWS, SEED, normalized
from src.myrtle import labels
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .edelweiss_device import reopen
from .jonquil_read import read
from .lilac_inputs import dataset

FAMILIES = ("all", "scope")


def flags(raw, z):
    groups = structure(raw)
    owner = {k: i for i, k in enumerate(dict.fromkeys(t[0] for t in groups))}
    truth = labels(raw).tolist()
    actual = [normalized(r["label"]) for r in raw]
    guess = z.argmax(-1)
    words, _ = integer(z.reshape(-1, 3))
    for (pid, _), g in groups.items():
        for h in range(2):
            if h == 0:
                rows = list(g.values())
            elif 0 in g and 2 in g and actual[g[0]] != actual[g[2]]:
                rows = [g[0], g[2]]
            else:
                continue
            for t in range(5):
                use = [t] if t < 4 else [1, 2, 3]
                ids = [(i, w) for w in use for i in rows]
                y = [truth[i] for i, w in ids]
                ans = tuple(int(guess[i, w]) for i, w in ids)
                ok = ans == tuple(y)
                good = solve([words[4 * i + w] for i, w in ids], y).feasible()
                check(not ok or good)
                yield (owner[pid], h, t), (ok, good, ans)


def measure(raw, before, after):
    size = len({key[0] for key in structure(raw)})
    arr = np.zeros((size, 2, 5, 8), "i")
    for (k, (a, b, c)), (j, (x, y, z)) in zip(flags(raw, before), flags(raw, after), strict=True):
        check(k == j)
        arr[k] += [1, a, x, a != x, b, y, b != y, c != z]
    return arr


def capture(part):
    j = Inputs.load(part)
    raw = dataset(part)
    data = {}
    for mode in ADAPTERS:
        old, new = read(part, mode, j), reopen(part, mode, j)
        check(np.array_equal(new[:, 0, 0], new[:, 1, 0]))
        for i, k in enumerate(DISPLAYS[:2]):
            data[k + "_" + mode] = measure(raw, old[:, i], new[:, i]).astype("u2")
    return data


def summary(part, data, draws=DRAWS):
    rows = []
    with np.load(RESULTS / f"edelweiss_{part}_passages.npz") as f:
        names = f["names"].tolist()
        prior = f["blocks"][:, :, 0]
        scope = f["pairs"][:, :, PAIRS.index("scope"), 1]
    w = weights(len(prior), draws)
    for name, q in data.items():
        a = q.astype("i")
        j = names.index(name)
        check(a.shape == (len(prior), 2, 5, 8))
        check((a[..., 1:] <= a[..., :1]).all() and (a[..., 3] <= a[..., 7]).all())
        check((a[..., 1] <= a[..., 4]).all() and (a[..., 2] <= a[..., 5]).all())
        check(
            np.array_equal(
                a[:, 0][:, :, [0, 1, 4]],
                prior[:, j][:, :, [TALLY.index(k) for k in ("n", "correct", "can")]],
            )
        )
        check(
            np.array_equal(
                a[:, 1, :4][:, :, [0, 1, 4]],
                scope[:, j][:, :, [RESPONSE.index(k) for k in ("n", "correct", "positive")]],
            )
        )
        check((a[:, 1, 4, 0] == a[:, 1, 3, 0]).all())
        u = (w @ a.reshape(len(a), -1).astype("f")).reshape(len(w), 2, 5, 8).astype("d")
        check(a[..., 0].max() * len(a) < 2**24 and u[..., 0].min() > 0)
        for h, group in enumerate(FAMILIES):
            for t, width in enumerate(LEVELS):
                z = u[:, h, t]
                n, old, new, move, earlier, after, flips, different = map(int, z[0])
                for k, base, target, changes, i in (
                    ("correct", old, new, move, 1),
                    ("possible", earlier, after, flips, 4),
                ):
                    check((changes + target - base) % 2 == 0 and changes >= abs(base - target))
                    gain = (changes + target - base) // 2
                    gap = 100 * (z[:, i + 1] - z[:, i]) / z[:, 0]
                    lo, hi = np.quantile(gap[1:], [0.025, 0.975])
                    rows.append(
                        dict(
                            part=part,
                            reader=name,
                            group=group,
                            width=width,
                            metric=k,
                            n=n,
                            before=base,
                            after=target,
                            gained=gain,
                            lost=changes - gain,
                            any_answer_change=different,
                            delta=gap[0],
                            low=lo,
                            high=hi,
                            draws=draws,
                            seed=SEED,
                        )
                    )
    return rows


def run(part, act):
    check(part in PARTS and act in ("export", "verify", "replay"))
    pre = "EDELWEISS-" + part.upper()
    check_seals(
        "EDELWEISS-DEVICE-PLAN", "EDELWEISS-DEVICE-CODE", "EDELWEISS-EFFECT-CODE", pre + "-GRADED"
    )
    if act != "export":
        check_seals(pre + "-EFFECT")
    name = f"edelweiss_{part}_effect"
    path = RESULTS / (name + ".npz")
    if act != "replay":
        data = capture(part)
        check(path.exists() or act == "export")
        save(path, data)
    with np.load(path) as a:
        records = summary(part, dict(a))
    if act == "export":
        write(name, records)
    check(table(name) == [{k: str(v) for k, v in x.items()} for x in records])
    print(part, act, len(records), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
