"""Full-panel counterfactual evaluation. Timing of purchased stages is a separate trial."""

import argparse
import json
from dataclasses import asdict

import numpy as np

from src.data import OUT
from src.title_choice import Predictor, buy, describe, fit

from .accounts_metrics import normalize, rouge
from .common import write
from .draft_fit import drafts
from .session_data import HOME, panel, references, strength

CONFIG = OUT / "first-title.json"
FAMILIES = ("first_bart", "first_pegasus")
QUOTAS = (0.25, 0.5, 0.75)


def records(part, family, choice=None):
    if choice is None:
        choice = json.loads((OUT / "first.json").read_bytes())["selection"][family]
    sources = panel(part)
    z = strength(part, choice)
    where = json.loads((HOME / "first" / f"addresses-{part}.json").read_bytes())
    views = references(part)
    ids = [i for i, row in enumerate(sources) if row.targets[1]]
    x = []
    target = []
    for i in ids:
        d = sources[i]
        a, b = where[str(i)][family]
        x.append(describe(d.words, z[i], a, b))
        initial = d.evaluate(a, 0) if d.targets[0] else np.nan
        long = d.evaluate(b, 1)
        title, summary = views[i]["released"]
        generated = rouge(normalize(title), d.targets[0]) if d.targets[0] else np.nan
        short = rouge(normalize(summary), d.targets[1])
        target.append((initial, long, generated, short))
    return np.array(ids), np.asarray(x), np.asarray(target)


def train():
    data = {}
    rows = []
    for family in FAMILIES:
        ids, x, y = records("dev", family)
        rng = np.random.default_rng(8322)
        groups = rng.permutation(len(ids)) % 6
        model, val = fit(x, y[:, 2] - y[:, 0], groups)
        data[family] = asdict(model)
        rows.extend(dict(family=family, **v, chosen=v["penalty"] == model.penalty) for v in val)
    CONFIG.write_text(json.dumps(data, indent=2) + "\n")
    write("first_title_dev", rows)


def evaluate(ids, x, y, model, generated):
    # All deployment rules are computed before examining who has a tiny reference.
    proposal = model.predict(x)
    n = len(ids)
    data = {"never": np.zeros(n), "always": np.ones(n)}
    for cap in QUOTAS:
        pct = int(cap * 100)
        count = round(cap * n)
        data[f"random{pct}"] = np.full(n, count / n)
        for tag, z in (
            ("predicted", proposal),
            ("confidence", x[:, -1]),
            ("short", -x[:, 0]),
            ("long", x[:, 0]),
        ):
            data[f"{tag}{pct}"] = buy(z, count).astype(float)
    eligible = np.isfinite(y[:, 0])
    assert np.array_equal(eligible, np.isfinite(y[:, 2]))
    change = np.where(eligible, y[:, 2] - y[:, 0], 0.0)
    for cap in QUOTAS:
        data[f"oracle{int(cap * 100)}"] = buy(change, round(cap * n)).astype(float)
    names = list(data)
    weights = np.stack(list(data.values()), axis=1)
    output = y[:, 0, None] + weights * change[:, None]
    calls = weights.sum(0)
    # This additional arm changes the long view as well.
    names.append("two_generators")
    output = np.column_stack([output, y[:, 2]])
    long = np.broadcast_to(y[:, 1, None], (n, len(names))).copy()
    long[:, -1] = y[:, 3]
    weights = np.column_stack([weights, np.ones(n)])
    calls = np.r_[calls, n]
    tokens = np.array([generated[i]["out_tokens"] for i in ids])
    trials = np.random.default_rng(371).multinomial(n, np.full(n, 1 / n), size=5000).astype("d")
    short_trials = trials @ long / n
    sub = trials[:, eligible]
    count = sub.sum(1, keepdims=True)
    titles = sub @ output[eligible] / count
    a = output[eligible].mean(0)
    b = long.mean(0)
    paired = (long[eligible] + output[eligible]) * 0.5
    totals = [
        dict(
            method=name,
            n=n,
            tiny_n=int(eligible.sum()),
            generate=calls[i],
            with_ref=weights[eligible, i].sum(),
            without_ref=weights[~eligible, i].sum(),
            title_tokens=tokens @ weights[:, i],
            bought=weights[:, i].mean(),
        )
        for i, name in enumerate(names)
    ]
    diffs = []
    for key, point, draw in [
        ("tiny", a, titles),
        ("short", b, short_trials),
        ("equal", 0.5 * (a + b), 0.5 * (titles + short_trials)),
        ("paired", paired.mean(0), sub @ paired / count),
    ]:
        for i, k in enumerate(names):
            totals[i][key] = point[i]
            if not k.startswith("predicted"):
                continue
            for j, m in enumerate(names):
                if k == m:
                    continue
                low, high = np.quantile(draw[:, i] - draw[:, j], [0.025, 0.975])
                diffs.append(
                    dict(
                        method=k,
                        base=m,
                        level=key,
                        difference=point[i] - point[j],
                        low=low,
                        high=high,
                    )
                )
    plan = [
        dict(
            index=i,
            score=s,
            **{name: int(v[j]) for name, v in data.items() if name.startswith("predicted")},
        )
        for j, (i, s) in enumerate(zip(ids, proposal, strict=True))
    ]
    return totals, diffs, plan


def test():
    fitted = json.loads(CONFIG.read_bytes())
    title = drafts("test", "tiny", additional=True)
    output = [[], [], []]
    for family in FAMILIES:
        records0 = records("test", family)
        result = evaluate(*records0, Predictor(**fitted[family]), title)
        for target, rows in zip(output, result, strict=True):
            target.extend(dict(family=family, **x) for x in rows)
    for name, value in zip(("_test", "_test_diff", "_plan"), output, strict=True):
        write("first_title" + name, value)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("train", "test"))
    a = p.parse_args()
    (test if a.job == "test" else train)()
