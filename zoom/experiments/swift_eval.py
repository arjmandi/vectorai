"""Grade fixed selections, charge all questions, and pair the same groups of novels."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .race_merge import TRIALS, restore
from .race_panel import display
from .swift_fit import State, chosen
from .swift_score import KEYS
from .volume_data import titles

BASES = ("free", "large", "fixed96", "cap4", "small", "fixed48", "fixed24", "fixed8")
METRICS = ("complete", "fraction", "reward")
BILLS = ("reads", "tokens", "padded", "build", "warm", "total")


def grade(v, mode, shown, method, bill):
    rec = v.values(shown, mode)
    primary = v.meta.aligned & (v.j != 37)
    for subset, inside in [
        ("primary", primary),
        ("four", primary & (v.meta.hops == 4)),
        ("one", primary & (v.meta.hops == 1)),
        ("corrected", v.meta.aligned),
        ("denominator", np.ones(v.n, bool)),
    ]:
        valid = v.meta.aligned if subset == "corrected" else primary
        d = {}
        for key in ("complete", "fraction", "words"):
            x = rec[key]
            if key != "words":
                x = x * valid[:, None]
            d[key] = x[inside].mean() if inside.any() else np.nan
        yield dict(
            book=v.j,
            method=method,
            mode=mode,
            subset=subset,
            count=int(inside.sum()),
            n=v.n,
            **d,
            **bill,
        )


def weights(ids):
    group, inv = np.unique(np.where(ids == 37, 35, ids), return_inverse=True)
    draws = np.random.default_rng(116903).multinomial(
        len(group), np.ones(len(group)) / len(group), 5000
    )
    return np.vstack([np.ones(len(group)), draws])[:, inv]


def bounds(x, family):
    ok = np.isfinite(x[1:])
    if not np.isfinite(x[0]) or not ok.any():
        return dict(effect=np.nan, lo=np.nan, hi=np.nan, low_adjusted=np.nan, high_adjusted=np.nan)
    r = 0.025 / family
    lo, hi, low, high = np.quantile(x[1:][ok], [0.025, 0.975, r, 1 - r])
    return dict(effect=x[0], lo=lo, hi=hi, low_adjusted=low, high_adjusted=high)


def summarize(tag, rows, live=False, part="test", matched=False):
    manifest, configs = chosen()
    if matched:
        data = pd.DataFrame(rows)
        if not live or not {"fixed96", "large", "cap4", "free", "small", "fixed24"} <= set(
            data.method
        ):
            raise ValueError("Missing new same-session measurements")
    else:
        prev = pd.read_csv(RESULTS / f"race_live_{part}_books.csv")
        use = prev[prev.method.isin(BASES)]
        data = pd.concat([pd.DataFrame(rows), use], ignore_index=True)
    index = np.array(sorted(set(data.book)))
    w = weights(index)
    data["reward"] = data.complete + 0.5 * data.fraction
    assert len(index) == (20 if part == "test" else 1)
    assert not data.duplicated(["book", "mode", "subset", "method"]).any()
    assert data["count"].eq(0).equals(data.complete.isna())
    log, comp = [], []
    focus = [manifest["either_" + k] for k in ("best", "efficient")]
    for (mode, subset), group in data.groupby(["mode", "subset"]):
        methods = sorted(set(group.method))
        assert set(methods) == set(data.method)
        assert set(focus) <= set(methods)
        assert len(group) == len(methods) * len(index)

        def panel(key, group=group, methods=methods):
            return (
                group.pivot(index="book", columns="method", values=key)
                .loc[index, methods]
                .to_numpy()
            )

        count = panel("count")
        total = panel("n")
        assert np.all(count == count[:, :1]) and np.all(total == total[:, :1])
        if part == "test":
            assert total[:, 0].sum() == 1953
            if subset in ("primary", "four"):
                assert count[:, 0].sum() == (1861 if subset == "primary" else 480)
        votes = w @ (count > 0)
        metrics = {}
        for k in (*METRICS, "words"):
            metrics[k] = np.divide(
                w @ np.nan_to_num(panel(k)), votes, out=np.full_like(votes, np.nan), where=votes > 0
            )
        for k in BILLS if live else BILLS[:2]:
            ar = panel(k)
            assert np.isfinite(ar).all() and (ar >= 0).all()
            metrics[k] = w @ ar
            if k in BILLS[:3]:
                metrics[k] /= w @ total
        for i, name in enumerate(methods):
            log.append(
                dict(
                    mode=mode,
                    subset=subset,
                    method=name,
                    eligible=int(count[:, i].sum()),
                    titles=int(votes[0, i]),
                    charged=int(total[:, i].sum()),
                    **{k: x[0, i] for k, x in metrics.items()},
                )
            )
        for selection, name in zip(("best", "efficient"), focus, strict=True):
            cfg = configs[name]
            peers = [
                "direct_" + str(cfg.width),
                "pairs_" + str(cfg.width),
                cfg.writer + "_0",
                "direct_best",
                "either_0",
            ]
            refs = list(dict.fromkeys([*BASES, *[manifest[role] for role in peers]]))
            for alt in refs:
                if alt == name or alt not in methods:
                    continue
                for field, x in metrics.items():
                    unit = field in ("build", "warm", "total")
                    i, j = methods.index(name), methods.index(alt)
                    if unit:
                        z = x[:, j] / x[:, i]
                    else:
                        z = x[:, i] - x[:, j]
                    primary = (
                        mode == "single"
                        and subset == "primary"
                        and alt in ("large", "fixed96")
                        and (field in METRICS[:2] or field in ("warm", "total"))
                    )
                    comp.append(
                        dict(
                            mode=mode,
                            subset=subset,
                            selection=selection,
                            method=name,
                            against=alt,
                            metric=field,
                            scale="speedup" if unit else "delta",
                            primary=primary,
                            **bounds(z, 8),
                        )
                    )
    write(tag, log)
    write(tag + "_diff", comp)
    for a in log:
        if (
            a["method"] in focus + ["fixed96", "large"]
            and a["mode"] == "single"
            and a["subset"] == "primary"
        ):
            print(a, flush=True)


def run():
    _, s = chosen()
    out = []
    for key in KEYS:
        specs = [p for p in s.values() if p.writer == key]
        model = restore("swift-" + key, rule="blend")
        for j in titles("test"):
            v = State(j, key).labels()
            for cfg in specs:
                d = cfg.width
                y = cfg.value(model, v.prior, v.cost, v.sel[:, :d], v.z[:, :d])
                for mode in TRIALS:
                    show = display(y, v.cost, mode)
                    out.extend(
                        grade(v, mode, show, cfg.name, dict(tokens=v.t[:, :d].sum(), reads=v.n * d))
                    )
            print(key, j, len(out), flush=True)
    tag = "swift_test"
    write(tag + "_books", out)
    summarize(tag, out)


if __name__ == "__main__":
    if sys.argv[1:] != ["test"]:
        raise ValueError("use test")
    run()
