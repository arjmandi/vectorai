"""Independent location and extent heads for each sparse retrieval law."""

import json

import numpy as np

from .guten import check
from .guten_features import Features
from .sparse_rank import CONFIG, METHODS

TARGETS = ("middle", "rank")
LAYERS = tuple((s, t) for s in ("initial", "read") for t in TARGETS) + (
    ("syntax", "extent"),
    ("reply", "extent"),
)


def observations(data, mode, kind):
    """No label, dense feature, outside reply or per-book question statistic."""
    check(mode in METHODS and kind in ("initial", "read"))
    keys = CONFIG[mode]
    left, right, start, stop, lo, hi, parent, peak, locus = (
        data[k] for k in ("left", "right", "start", "stop", "lo", "hi", "parent", "peak", "locus")
    )
    check(((start <= lo) & (lo <= left) & (left < right) & (right <= hi) & (hi <= stop)).all())
    check(((left <= peak) & (peak < right) & (left <= locus) & (locus < right)).all())
    n, k = left.shape
    f = {}

    def add(key, x):
        check(key not in f)
        f[key] = np.broadcast_to(x, (n, k))

    for domain, terms in (
        ("wide", ("bm25", "small", *keys, "fusion")),
        ("local", ("small", *keys, "mix", "rank")),
    ):
        for name in terms:
            tag = domain + "_" + name
            val = data[tag]
            add(tag, val)
            add("gap_" + tag, val[:, :1] - val)
            add(tag + "_rank", data[tag + "_rank"])
    h = (left + right - 1) * 0.5
    add("candidate", np.arange(k)[None])
    add("peak_left", peak - left)
    add("peak_right", right - 1 - peak)
    add("peaks_apart", np.abs(peak - locus))
    add("length", stop - start)
    add("core", right - left)
    add("lead", left - start)
    add("tail", stop - right)
    add("where", (h - start) / (stop - start))
    add("has_first_parent", parent == parent[:, :1])
    add("distance_first", np.abs(h - h[:, :1]))
    a, b = peak, peak + 1
    if kind == "read":
        add("raw", data["reply_raw"])
        add("margin", data["reply_margin"])
        a, b, _, _, i, j, m, p = np.moveaxis(data["coords"], 2, 0)
        check(((lo <= a) & (a < b) & (b <= hi) & (i >= 0) & (i < j) & (j <= m) & (m <= p)).all())
        mid = (a + b - 1) * 0.5
        add("words", b - a)
        add("width", j - i)
        add("question_length", p - m)
        add("visible_tokens", m)
        add("inside", (mid >= left) & (mid < right))
        add("left", a - lo)
        add("right", hi - b)
        add("word_shift", mid - h)
        add("word_error", np.abs(mid - h))
        add("peak_off", mid - peak)
        add("peak_dist", np.abs(mid - peak))
        add("locus_dist", np.abs(mid - locus))
        for i, z in enumerate(np.moveaxis(data["other"], 2, 0)):
            add(f"signal{i}", z)
        pos, end, amount = np.moveaxis(data["starts"], 3, 0)
        check(((amount >= 0) & (amount <= 1)).all())
        for name, keep in (
            ("same", pos == a[..., None]),
            ("inside", (pos >= left[..., None]) & (pos < right[..., None])),
            ("near", np.abs((pos + end - 1) * 0.5 - mid[..., None]) <= 16),
        ):
            add("mass_" + name, (amount * keep).sum(-1))
        add("sum", amount.sum(-1))
        add("top", amount[..., 0])
    x = np.ascontiguousarray(np.stack(list(f.values()), axis=-1), dtype="f")
    check(x.shape == (n, k, len(f)) and np.isfinite(x).all())
    return Features(tuple(f), x, (a + b - 1) * 0.5, np.stack((a, b), 2), parent, stop - start)


class TreeSet:
    def __init__(self, path, mode):
        import lightgbm as lgb

        record = json.loads(path.read_bytes())
        check(record["mode"] == mode and mode in METHODS)
        data = record["weights"]
        self.mode = mode
        self.entries = {}
        for s, t in LAYERS:
            item = data[s + "." + t]
            self.entries[s, t] = (tuple(item["inputs"]), lgb.Booster(model_str=item["model"]))
        check(len(data) == len(LAYERS))

    def predict(self, s, t, names, x):
        reference, model = self.entries[s, t]
        check(tuple(names) == reference and x.shape[-1] == len(names))
        a = np.ascontiguousarray(x.reshape(-1, x.shape[-1]))
        z = model.predict(a, num_threads=1, raw_score=True)
        check(np.isfinite(z).all())
        return z.reshape(x.shape[:-1])

    def location(self, k, x):
        result = {t: self.predict(k, t, x.names, x.x) for t in TARGETS}
        return 0.5 * result["middle"] + 0.5 * result["rank"]

    def extent(self, k, batch):
        return self.predict(k, "extent", batch.names, batch.x)
