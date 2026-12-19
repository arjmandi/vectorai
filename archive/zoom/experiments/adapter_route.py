"""Fit on four disjoint books and select on four more before the 20-book deployment."""

import json
import sys

import numpy as np
from catboost import CatBoostRegressor

from src.call_query import Call, features, replay

from .adapter_fit import SAVE, TEMP
from .common import bootstrap, write
from .library_choice import Truth
from .library_route import HOME, original
from .library_scores import gate

PRIORS = ("raw_copy", "raw_best", "dual")
PRICES = (0.0, 0.1, 0.25, 0.4, 0.5, 0.65, 0.75, 0.9, 1.0)
KINDS = (
    "constant",
    "length",
    "entropy",
    "support",
    "low_length",
    "low_entropy",
    "low_support",
    "linear",
    "tree",
)
NAMES = ("complete8", "share8", "complete32", "share32")
PAY = np.array([0.5, 0.25, 0.5, 0.25])
CHOICE = SAVE / "call.json"


def forecast(part):
    phase = part.split("_")[0]
    stress = part.endswith("_masked")
    _, qs, _ = original(phase, stress)
    size, p, c = gate(phase, stress)
    return features(qs, p, c, size)


def load():
    with np.load(SAVE / "call.npz") as v:
        return Call(**dict(v), tree=CatBoostRegressor().load_model(str(SAVE / "call.cbm")))


def quality(part):
    truth = Truth(part.split("_")[0])

    def vals(a, b):
        x, y = truth.share(a), truth.share(b)
        return np.column_stack([x == 1, x, y == 1, y])

    with np.load(TEMP / f"retrieved-{part}.npz") as v:
        table = {k: vals(v[k][:, :8], v[k]) for k in ("static", *PRIORS)}
    with np.load(HOME / f"library_{part}_forecast.npz") as v:
        table["count"] = vals(v["main8"], v["main32"])
    return table, truth.groups["primary"], truth.id


def score(y, a, b, keep, use):
    val = np.where(use[:, None], a, b)
    gain = (a - b) @ PAY
    share = use.mean()
    mix = b + share * (a - b)
    raw = val[keep].mean(0)
    cost = mix[keep].mean(0) @ PAY
    value = raw @ PAY
    worst = np.maximum(y["count"][keep].mean(0), y["dual"][keep].mean(0))
    deficit = float(max(0, (worst - raw).max()))
    return dict(
        n=len(use),
        eligible=keep.sum(),
        **dict(zip(NAMES, raw, strict=True)),
        fraction=share,
        objective=value,
        mixture=cost,
        improvement=value - cost,
        loss=deficit,
        valid=deficit <= 0.01 + 1e-12,
        buy_gain=gain[keep & use].mean() if (keep & use).any() else 0,
    )


def fit():
    x = forecast("val")
    y, keep, ids = quality("val")
    train = keep & (ids < 20)
    val = ids >= 20
    assert np.unique(ids[train]).size == np.unique(ids[val]).size == 4
    price = {k: float(y[k][train].mean(0) @ PAY) for k in PRIORS}
    model = max(PRIORS, key=lambda k: price[k])
    delta = (y[model] - y["static"]) @ PAY
    mu = x[train].mean(0)
    scale = np.maximum(1.0e-3, x[train].std(0))
    d = (x[train] - mu) / scale
    linear = np.linalg.solve(d.T @ d + 50 * np.eye(d.shape[1]), d.T @ delta[train])
    tree = CatBoostRegressor(
        iterations=80,
        depth=3,
        learning_rate=0.05,
        random_seed=37,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
    )
    tree.fit(x[train], delta[train])
    tree.save_model(str(SAVE / "call.cbm"))
    np.savez(SAVE / "call.npz", mu=mu, scale=scale, linear=linear)
    reader = load()
    rows = []
    t = {k: v[val] for k, v in y.items()}
    for kind in KINDS:
        a = reader.score(x[val], kind)
        for rate in PRICES:
            use = replay(a, rate)
            r = score(t, t[model], t["static"], keep[val], use)
            rows.append(dict(kind=kind, rate=rate, model=model, **r))
    write("adapter_route_val", rows)

    def key(r):
        return (
            not r["valid"],
            0 if r["valid"] else r["loss"],
            r["fraction"],
            -r["objective"],
            KINDS.index(r["kind"]),
        )

    chosen = min(rows, key=key)
    middle = max(
        [r for r in rows if 0.25 <= r["rate"] <= 0.75],
        key=lambda r: (r["improvement"], -r["fraction"]),
    )
    by = {k: min([v for v in rows if v["kind"] == k], key=key) for k in KINDS}
    plan = dict(expensive=model, train=price, chosen=chosen, middle=middle, controls=by)
    CHOICE.write_text(json.dumps(plan, default=lambda v: v.item(), indent=2) + "\n")
    print(price, chosen, middle, flush=True)


def report(part):
    plan = json.loads(CHOICE.read_text())
    x = forecast(part)
    t, ok, books = quality(part)
    c = load()
    labels = {"chosen": plan["chosen"], "middle": plan["middle"], **plan["controls"]}
    for kind in KINDS:
        labels[f"matched_{kind}"] = dict(plan["chosen"], kind=kind)
    for k in PRIORS:
        labels[k] = dict(model=k, rate=1.0, kind="constant")
    rows = []
    diff = []
    for name, r in labels.items():
        use = replay(c.score(x, r["kind"]), r["rate"])
        model = r["model"]
        a, b = t[model], t["static"]
        record = score(t, a, b, ok, use)
        rows.append(dict(name=name, kind=r["kind"], model=model, rate=r["rate"], **record))
        avg = np.where(use[:, None], a, b)
        mix = b + use.mean() * (a - b)
        for label, ref in [
            ("count", t["count"]),
            ("dual", t["dual"]),
            ("direct", a),
            ("static", b),
            ("mixture", mix),
        ]:
            z = avg - ref
            for metric, v in zip((*NAMES, "utility"), (*z.T, z @ PAY), strict=True):
                value, low, high = bootstrap(v[ok], books[ok], 5000)
                diff.append(
                    dict(name=name, metric=metric, base=label, value=value, low=low, high=high)
                )
    write(f"adapter_route_{part}", rows)
    write(f"adapter_route_{part}_diff", diff)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        else:
            assert job in ("test", "test_masked")
            report(job)
