"""Verify the earlier cuts, then fit conditional risk using the paid tuning records."""

import json
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np

from src.beacon import require, visible_only
from src.margin import SIMPLE, TREES, Cuts, direct, mixture, plan
from src.margin_fit import HOME, META, Forecast
from src.nearby import design
from src.velocity_store import check_seals

from .common import write
from .nearby_data import BANK, shrink, subset
from .nearby_fit import fit
from .value_data import get


@dataclass
class Panel:
    cuts: Cuts
    sites: np.ndarray
    labels: dict
    audit: dict

    @property
    def mask(self):
        return ~self.cuts.same & self.labels["source"][:, None]


def features(panel, y):
    with np.load(BANK / f"{panel}_posterior_main.npz") as f:
        from .value_data import archive

        with np.load(archive(panel, "input")) as raw:
            rows = raw["rows"]
            require(
                np.array_equal(f["ids"][rows], raw["ids"])
                and all(np.array_equal(v, raw[k]) for k, v in y.items()),
                "Different earlier views",
            )
        ix = (rows[:, None] * 8 + np.arange(8)).ravel()
        x, p = shrink(f["logit"], f["ptr"], ix)
    t = perf_counter()
    cuts = plan(y, x, p)
    seconds = perf_counter() - t
    for j, width in enumerate([64, 96, 128]):
        with np.load(BANK / f"crop_main_{panel}_w{width}.npz") as f:
            require(
                np.array_equal(rows, f["rows"])
                and np.array_equal(cuts.spans[:, j], f["origins"].reshape(-1, 2)),
                "Changed a proposed cut",
            )
    error = 0.0
    for d in np.random.default_rng(42).permutation(len(ix))[:128]:
        for j, (left, right) in enumerate(cuts.spans[d]):
            ref = direct(x[p[d] : p[d + 1]], left, right)
            error = max(error, np.max(abs(cuts.support[d, j] - ref)))
    require(error < 1e-8, "Direct coverage differs")
    stream = subset(panel, y)
    sites = design(y, stream.features(y, "bag"))[0]
    return (
        cuts,
        sites,
        dict(
            panel=panel,
            requests=len(rows),
            passages=len(ix),
            positions=len(x),
            cuts=len(ix) * 3,
            seconds=seconds,
            checked=512,
            error=error,
        ),
    )


def read(panel):
    require(panel in ("tune", "check"), "Design sets only")
    raw, paid, grades = get(panel)
    y = visible_only(raw)
    cuts, sites, audit = features(panel, y)
    src = grades["source"].ravel().astype(bool)
    require(np.array_equal(cuts.paid, paid[..., 6].reshape(-1, 4)), "Wrapped fees changed")
    g = grades["grade"][..., 1:, 1].reshape(-1, 4).astype(float)
    require((g >= 0).all() and (g <= 1).all() and np.isfinite(g).all(), "Nonfinite marks")
    r = paid[..., :2].reshape(-1, 4, 2)
    same = np.all(r[:, :3] == r[:, 3:], 2)
    with np.load(BANK / f"{panel}_doc.npz") as f:
        idx = f["ptr"][raw["ids"].ravel(), None]
        doc = f["slots"]
        lo = doc[idx + cuts.spans[:, :3, 0], 0]
        hi = doc[idx + cuts.spans[:, :3, 1] - 1, 1]
    require(
        np.all((r[:, :3, 0] >= lo) & (r[:, :3, 1] <= hi)), "Response outside its purchased crop"
    )
    hidden = (r[:, 3:, 0] < lo) | (r[:, 3:, 1] > hi)
    delta = g[:, 3:] - g[:, :3]
    marks = dict(
        source=src,
        grade=g,
        same=same,
        hidden=hidden,
        change=delta,
        harm=np.maximum(0.0, delta),
        article=np.repeat(grades["cluster"], 8),
    )
    # Different kernels can grade identical inputs differently. Use the full action at a tie.
    audit.update(
        sources=src.sum(),
        available=(src[:, None] & ~cuts.same).sum(),
        equal_input=cuts.same.sum(),
        equal_input_diff=(cuts.same & ~same).sum(),
        equal_input_grade=(cuts.same & (delta != 0.0)).sum(),
    )
    return Panel(cuts, sites, marks, audit)


def main():
    check_seals("MARGIN-PLAN", "MARGIN-FIT-CODE")
    d = read("tune")
    mask = d.mask
    y = d.labels["harm"][mask]
    fn = {}
    hashes = {}
    rows = []
    for view in SIMPLE:
        x = d.cuts.inputs(view)[mask]
        w = mixture(x, y)
        fn[view] = w.tolist()
        grad = (x.T @ (x @ w - y)) / len(y)
        slack = min(0.0, grad.min()) - grad @ w
        rows.append(
            dict(
                name=view,
                pairs=len(y),
                features=x.shape[1],
                slack=slack,
                seconds=0.0,
                trees=0,
                bytes=0,
                sha=sha256(x.tobytes() + y.tobytes()).hexdigest(),
            )
        )
    HOME.mkdir(exist_ok=True, parents=True)
    for view in TREES:
        x = d.cuts.inputs(view, d.sites)[mask]
        stats = fit(x, y, "repair", HOME / (view + ".cbm"))
        hashes[view] = stats["sha"]
        rows.append(dict(name="tree_" + view, pairs=len(y), features=x.shape[1], slack="", **stats))
        print(view, x.shape, stats["seconds"], flush=True)
    data = dict(
        simple=fn,
        trees=hashes,
        inputs=sha256(
            d.cuts.spans.tobytes()
            + d.cuts.support.tobytes()
            + d.sites.tobytes()
            + mask.tobytes()
            + y.tobytes()
        ).hexdigest(),
    )
    META.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    answers = Forecast().forecast(d.cuts, d.sites)
    for r in rows:
        a = answers[r["name"]][mask]
        r.update(estimate=a.mean(), target=y.mean(), mse=np.mean((a - y) ** 2))
    write("margin_fit", rows)
    write("margin_inputs", [d.audit])


if __name__ == "__main__":
    main()
