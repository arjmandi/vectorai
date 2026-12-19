"""Independent calibration, numerical audit, candidate misses, and equal-budget counterfactuals."""

import argparse
import json
from functools import lru_cache
from itertools import product

import numpy as np

from src.data import OUT, RESULTS
from src.inspection_pairs import Policy

from .beam_policy import paired
from .common import write
from .duet_scores import LARGE, PRICE, Panel


def fixed(d):
    yield "prior", d.score("gap", dict(kind="gap", cut=0))
    for k in ["top2", "beam1", "beam2"]:
        yield k, d.score("base", dict(name=k))
    valid = d.eligible[:, None]
    count = d.width[:, None]
    active = np.arange(4)[None, :] < count
    for use, target in product([0.0, 0.5, 1.0], [0, 1]):
        if not use and target:
            continue
        tilt = d.small if not target else np.clip(d.small - 14.0, -10.0, 0.0)
        rank = np.where(active, d.prior + use * tilt, -np.inf)
        order = np.argsort(-rank, axis=1, kind="stable")
        paid = d.tiny.sum(1) * d.eligible * (use > 0)
        if use:
            hits = d.compare(d.ids[d.i, order[:, 0]])
            yield f"small_{use}_{target}", dict(em=hits == 2, price=paid * PRICE)
        for k, r, w in product([1, 2, 3, 4], [1, 2], [0.0, 0.2, 0.5, 1.0]):
            obs = d.obs[:, :, :r].max(2)
            sel = order[:, :k]
            valid_at = valid & (np.arange(k)[None, :] < count)
            cost = np.take_along_axis(d.bytes[:, :, :r].sum(2), sel, axis=1)
            billed = paid * PRICE + (cost * valid_at).sum(1)
            val = obs + w * np.where(active, rank, 0.0)
            pick = np.where(valid_at, np.take_along_axis(val, sel, axis=1), -np.inf).argmax(1)
            hits = d.compare(d.ids[d.i, sel[d.i, pick]])
            yield f"static_{use}_{target}_{k}_{r}_{w}", dict(em=hits == 2, price=billed)


def report(d, frame, choices, root):
    records = []
    n = len(d.i)
    base = frame["beam2"]
    for k, item in frame.items():
        y = item["em"].astype(int)
        pred = choices.get(k, [])
        small = item["checks"].mean()
        late = ~d.limit
        extra = np.full(n, np.nan)
        records.append(
            dict(
                method=k,
                n=n,
                correct=y.sum(),
                em=y.mean(),
                recall=item["recall"].mean(),
                large=item["large"].mean(),
                small=item["small"].mean(),
                price=item["price"].mean(),
                ratio=base["price"].mean() / max(item["price"].mean(), 1.0e-12)
                if item["price"].sum()
                else np.nan,
                calls=item["calls"].mean(),
                small_checks=small,
                fallback=item["fallback"].mean(),
                zero=item["zero"].mean(),
                changes=item["changed"].sum(),
                late=late.sum(),
                late_em=y[late].mean(),
                late_fallback=item["fallback"][late].mean(),
                default_folds=sum(x["family"] == "base" for x in pred),
                minimum=item.get("minimum", extra).mean(),
                proof=item.get("verification", extra).mean(),
                rounds=item.get("rounds", extra).mean(),
                disagreement=item.get("different", extra).sum(),
                **paired(y - base["em"].astype(int)),
            )
        )
    write(root, records)
    diffs = []
    for k, x in frame.items():
        if not k.startswith(
            ("both_", "direct_", "joint_", "cheap_", "verify_", "small_", "agreement_")
        ):
            continue
        for b, y in frame.items():
            if k == b:
                continue
            if b not in ("beam1", "beam2", "verify_high", "verify_near") and (
                b.split("_")[-1] != k.split("_")[-1] or "reverse_" in b
            ):
                continue
            diffs.append(
                dict(
                    method=k,
                    baseline=b,
                    price_change=(x["price"] - y["price"]).mean(),
                    **paired(x["em"].astype(int) - y["em"].astype(int)),
                )
            )
    write(root + "_difference", diffs)
    f = {}
    for k, x in frame.items():
        f[k] = np.column_stack(
            [
                x["em"],
                x["price"],
                x["large"],
                x["small"],
                x["calls"],
                x["checks"],
                x["fallback"],
                x["changed"],
                x["ids"],
            ]
        ).astype("f")
    np.savez_compressed(RESULTS / (root + ".npz"), **f)
    print(root, "summarized", len(records), flush=True)


def score(d, rules):
    @lru_cache(maxsize=None)
    def trial(serial):
        p = json.loads(serial)
        return d.score(p["family"], p["config"], audit=True)

    def evaluated(cfg):
        return trial(json.dumps(cfg, sort_keys=True))

    frame = {name: d.score("base", dict(name=name)) for name in ["beam1", "beam2", "top2"]}
    frame["prior"] = d.score("gap", dict(kind="gap", cut=0))
    frame["small_all"] = d.score("small", dict(kind="small", limit=1.0e4, cut=0.0))
    for k, cfg in d.rules.items():
        if k.startswith("verify_"):
            par = cfg["config"]
            p = dict(
                small_cap=0.0,
                small_target=0.0,
                small_slope=1.0,
                big_cap=par["cap"],
                big_target=par["target"],
                big_slope=par["slope"],
                outside=par["outside"],
                directions=par["directions"],
                base="beam2",
            )
            x = d.score("direct", p, True)
            y = d.verify(Policy(**par), True)
            assert np.array_equal(x["ids"], y.ids) and np.array_equal(x["large"], y.tokens)
            frame[k] = x
    expanded = []
    for row in rules:
        line = row.copy()
        for k, p in row.items():
            if p["family"] in {"joint", "both"}:
                line["reverse_" + k] = dict(family="joint_reverse", config=p["config"])
        expanded.append(line)
    labels = {
        k: [r.get(k, r.get(k.removeprefix("reverse_"))) for r in expanded]
        for k in set().union(*(set(row) for row in expanded))
    }
    for key in sorted(labels):
        sources = labels[key]
        if len(sources) == 1:
            frame[key] = evaluated(sources[0])
        else:
            blocks = [evaluated(cfg) for cfg in sources]
            result = {}
            for col in set().union(*(set(v) for v in blocks)):
                if any(col not in v for v in blocks):
                    # An unmodified full-search fallback fold uses no verification chips.
                    if col not in {"minimum", "verification", "rounds", "different"}:
                        raise KeyError(col)
                    if any(cfg["family"] not in LARGE | {"base"} for cfg in sources):
                        continue
                tmpl = next(v[col] for v in blocks if col in v)
                z = np.zeros_like(tmpl)
                for i, v in enumerate(blocks):
                    m = d.fold == i
                    if col in v:
                        z[m] = v[col][m]
                result[col] = z
            frame[key] = result
        if key.startswith("reverse_"):
            j = key.removeprefix("reverse_")
            assert np.array_equal(frame[j]["ids"], frame[key]["ids"])
    return frame, labels


def hull(x, y):
    idx = np.lexsort((-y, x))
    keep = []
    for j in idx:
        if keep and (x[j] == x[keep[-1]] or y[j] <= y[keep[-1]]):
            continue
        while len(keep) > 1:
            a, b = keep[-2:]
            if (x[b] - x[a]) * (y[j] - y[b]) < (y[b] - y[a]) * (x[j] - x[b]):
                break
            keep.pop()
        keep.append(j)
    return keep


def envelope(d, frames, n=2500):
    static = {k: v for k, v in fixed(d)}
    for label, subset in [("static", static)]:
        keys = list(subset)
        price = np.stack([subset[k]["price"] for k in keys], 1)
        quality = np.stack([subset[k]["em"] for k in keys], 1)
        x = price.mean(0)
        y = quality.mean(0)
        ids = hull(x, y)
        write(
            f"duet_{d.split}_{label}",
            [dict(method=k, price=x[i], em=y[i], hull=i in ids) for i, k in enumerate(keys)],
        )
        tests = [
            (name, k)
            for name, frame in frames.items()
            for k in frame
            if not k.startswith("reverse_")
        ]
        work = np.stack([frames[g][key]["price"] for g, key in tests], 1)
        mark = np.stack([frames[g][key]["em"] for g, key in tests], 1)
        orig = np.interp(work.mean(0), x[ids], y[ids])
        rng = np.random.default_rng(7441)
        columns = np.column_stack([price, quality, work, mark]).astype("d")
        dist = np.zeros((n, len(tests)))
        z = len(keys)
        for a in range(0, n, 128):
            count = min(n - a, 128)
            r = rng.multinomial(len(d.i), np.full(len(d.i), 1.0 / len(d.i)), size=count).astype("d")
            mean = (r @ columns) / len(d.i)
            for i, row in enumerate(mean):
                c = row[:z]
                p = row[z : z + z]
                j = hull(c, p)
                dist[a + i] = row[-len(tests) :] - np.interp(
                    row[2 * z : 2 * z + len(tests)], c[j], p[j]
                )
        lo, hi = np.quantile(dist, [0.025, 0.975], axis=0)
        items = []
        for i, (group, k) in enumerate(tests):
            w = work[:, i].mean()
            hit = mark[:, i].mean()
            j = min(len(ids) - 1, int(np.searchsorted(x[ids], w)))
            first = ids[max(0, j - 1)] if w <= x[ids[-1]] else ids[-1]
            last = ids[j]
            a = (w - x[first]) / (x[last] - x[first]) if first != last else 0.0
            cost = np.interp(hit, y[ids], x[ids], right=np.nan)
            items.append(
                dict(
                    calibration=group,
                    method=k,
                    price=w,
                    em=hit,
                    frontier=orig[i],
                    delta=hit - orig[i],
                    lo=lo[i],
                    hi=hi[i],
                    left=keys[first],
                    right=keys[last],
                    right_fraction=a,
                    matched_price=cost,
                    ratio=cost / w if w > 0 else np.nan,
                )
            )
        write(f"duet_{d.split}_{label}_difference", items)


def run(split):
    d = Panel(split)
    frames = {}
    for variant in ["train"] + (["held"] if split == "test" else []):
        rules = json.loads((OUT / f"duet_{variant}.json").read_bytes())
        frames[variant], labels = score(d, rules)
        report(d, frames[variant], labels, f"duet_{variant}_{split}")
    envelope(d, frames)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["tune", "test"])
    a = p.parse_args()
    for part in a.splits:
        run(part)
