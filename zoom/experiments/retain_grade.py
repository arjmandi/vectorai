"""Read the development lock, price every policy, and grade floor protection."""

import numpy as np
import pandas as pd

from src.clause_data import RESULTS, read
from src.retain import OTHER, choices

from .common import write
from .elastic_grade import MAIN, inputs
from .hinge_grade import draws, parts
from .retain_select import COUNTS, METRICS, process, selected, summary


def paired(labels, store, den, mask, spec, part, sample):
    a = spec["primary"]["rule"]
    joint = spec["control"]["rule"]
    reference = tuple(dict.fromkeys([*OTHER, *[z["rule"] for z in spec.values()]]))
    index = {k: labels.index(k) for k in reference}
    w = np.vstack([mask, sample * mask]).astype(float)
    y = w @ den

    def draw(k):
        return np.divide(w @ store[:, index[k]], y, out=np.full_like(y, np.nan), where=y > 0)

    main = draw(a)
    for k in reference:
        # Keep a zero contrast if a control has exactly the same policy.
        if k == a and k != joint:
            continue
        alt = draw(k)
        delta = main - alt
        l3, l95, h95, h3 = np.nanquantile(
            delta[1:], [0.025 / 3, 0.025, 0.975, 1 - 0.025 / 3], axis=0
        )
        for t, key in enumerate(METRICS):
            note = part == "clean" and (k, key) in (
                ("reserve", "hit"),
                ("elastic", "coverage"),
                (joint, "coverage"),
            )
            yield dict(
                split=part,
                method=a,
                control=k,
                metric=key,
                primary=note,
                value=main[0, t],
                base=alt[0, t],
                change=delta[0, t],
                lo=l3[t] if note else l95[t],
                hi=h3[t] if note else h95[t],
                nominal_lo=l95[t],
                nominal_hi=h95[t],
                samples=np.isfinite(delta[1:, t]).sum(),
            )


def integrity(frame):
    original = pd.read_csv(RESULTS / "elastic_scores.csv")
    old = original[original.reader == MAIN].set_index(["split", "rule"])
    df = frame.set_index(["split", "rule"])
    for q in ("fixed", "reserve", "elastic", "half"):
        for split in ("clean", "official", "similar"):
            new = df.loc[(split, q)]
            ref = old.loc[(split, q)]
            for k, v in (
                ("views", "views"),
                ("all_empty", "blanks"),
                ("coverage", "coverage"),
                ("total_words", "paid"),
                ("one", "single"),
                ("many", "several"),
                ("first", "small"),
                ("lost_views", "worse"),
                ("new_views", "better"),
            ):
                target = ref[v] if k != "first" else ref[v] * ref.mentioned
                if not np.isclose(new[k], target, atol=1e-10, rtol=0.0):
                    raise ArithmeticError(
                        f"Original panel drifted {split} {q} {k} {new[k]} {target}"
                    )


def run():
    b = read("test")
    ans = b.marks(release=True)
    spec = selected()
    groups = parts(b)
    sample = draws(b, seed=8371)
    _, p, _, _ = next(inputs(b, ans, (MAIN,)))
    labels, store, den, record, work = process(b, ans, p, choices())
    rows, delta, case = [], [], []
    for k, v in groups.items():
        rows.extend(dict(split=k, **r) for r in summary(labels, store, den, record, v))
        if k != "similar":
            delta.extend(paired(labels, store, den, v, spec, k, sample))
    integrity(pd.DataFrame(rows))
    for key in dict.fromkeys([*OTHER, *[r["rule"] for r in spec.values()]]):
        v = record[:, labels.index(key)]
        case.extend(
            dict(rule=key, doc=i, clean=groups["clean"][i], **dict(zip(COUNTS, z, strict=True)))
            for i, z in enumerate(v)
        )
    primary = [r for r in delta if r["primary"]]
    if len(primary) != 3:
        raise ArithmeticError("Primary contrasts collided")
    for x in primary:
        print(x["control"], x["metric"], x["change"], x["lo"], x["hi"], flush=True)
    for suffix, data in [("scores", rows), ("effects", delta), ("work", work), ("docs", case)]:
        write("retain_" + suffix, data)


if __name__ == "__main__":
    run()
