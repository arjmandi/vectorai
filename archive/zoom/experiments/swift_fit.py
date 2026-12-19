"""Select the cheap-writer / adapted-reader combination using development books only."""

import json
import sys
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.data import OUT
from src.fragment_rank import marks
from src.library_search import order, take
from src.race_review import DEPTHS, NAMES, features, update
from src.reading_budget import log_wait

from .common import write
from .hop_eval import Evidence
from .race_merge import fit, stack
from .race_panel import Panel
from .swift_score import KEYS, file
from .volume_data import full, gold, titles
from .word_limits import full_labels

PLAN = OUT / "swift.json"
WIDTH = (0, *DEPTHS)


class State(Panel):
    def __init__(self, j, key):
        self.j = j
        self.x = full(j)
        with np.load(file(j)) as f:
            self.ids = f["ids"]
            self.prior = f[key]
            self.sel = f[key + "_sel"]
            self.z = f[key + "_z"]
            self.t = f[key + "_t"]
        self.selected = take(self.ids, self.sel)
        self.n = len(self.ids)
        self.words = np.array([len(t.split()) for t in self.x["docs"]], "i")
        self.cost = self.words[self.ids]
        assert self.sel.shape == self.z.shape == self.t.shape == (
            self.n,
            96,
        ) and self.prior.shape == self.ids.shape == (self.n, 512)
        assert (
            np.isfinite(self.z).all()
            and (self.t > 0).all()
            and np.array_equal(order(self.prior, 96), self.sel)
        )

    def labels(self):
        y = gold(self.j)
        self.meta = e = Evidence(self.x, y)
        labels = full_labels(self.x, y)
        self.required = e.needed[:, None]
        self.hit = take(labels["hits"], self.ids)
        self.subsets = {"primary": e.aligned & (self.j != 37)}
        return self

    def samples(self):
        if self.j not in titles("val"):
            raise ValueError("Calibration reserved for development")
        loc, hit, _ = marks(gold(self.j), self.ids)
        a, w = self.prior[loc], self.cost[loc]
        for width in DEPTHS:
            k = self.sel[loc, :width]
            x = features(a, w, k, self.z[loc, :width])
            target = take(hit, k)
            weight = np.full(target.size, 96.0 / (len(DEPTHS) * width))
            yield x.reshape(-1, x.shape[-1]), take(a, k).ravel(), target.ravel(), weight


@dataclass(frozen=True)
class Config:
    writer: str
    width: int
    rule: str
    strength: float
    price: float

    @property
    def name(self):
        return f"{self.writer}_{self.width}_{self.rule}_{self.strength:g}_{self.price:g}"

    def value(self, net, a, w, sel, z):
        raw = a
        if self.width:
            if z.shape != (len(a), self.width) or sel.shape != z.shape:
                raise ValueError("Exactly the paid columns are required")
            raw = update(a, sel, net.change(features(a, w, sel, z), self.rule), self.strength)
        return raw - self.price * log_wait(w, 1024)


def proposals(v, key, net):
    fee = log_wait(v.cost, 1024)
    for price in (0.5, 1.0, 1.5):
        yield Config(key, 0, "none", 0.0, price), v.prior - price * fee
    for d in DEPTHS:
        k = v.sel[:, :d]
        x = features(v.prior, v.cost, k, v.z[:, :d])
        for method in NAMES:
            change = net.change(x, method)
            for strength in (0.5, 1.0):
                working = update(v.prior, k, change, strength)
                for price in (0.5, 1.0, 1.5):
                    yield Config(key, d, method, strength, price), working - price * fee


def choose(table, channel):
    rows = table if channel == "either" else table[table.writer == channel]
    if set(rows.width) != set(WIDTH):
        raise ValueError("Missing depth")
    rows = rows.sort_values(["reward", "tokens", "name"], ascending=[False, True, True])
    best = rows.iloc[0]
    good = rows[rows.reward >= best.reward - 0.01].width.min()
    fixed = {f"{channel}_{d}": rows[rows.width == d].iloc[0]["name"] for d in WIDTH}
    fixed[f"{channel}_best"] = best["name"]
    fixed[f"{channel}_efficient"] = fixed[f"{channel}_{good}"]
    return fixed


def calibrate(key, ledger, forms, log):
    tag = "swift-" + key
    dev = {j: State(j, key).labels() for j in titles("val")}
    training = {j: stack(v.samples()) for j, v in dev.items()}
    for fold in (0, 1, 2, 3, -1):
        net = fit(training, tag, fold, log)
        for j, v in dev.items():
            if j % 4 != fold:
                continue
            for cfg, y in proposals(v, key, net):
                forms[cfg.name] = asdict(cfg)
                d = cfg.width
                ledger.append(
                    dict(
                        name=cfg.name,
                        **asdict(cfg),
                        **v.development(y, "single"),
                        tokens=v.t[:, :d].sum() / v.n,
                    )
                )
            print("validated", j, key, len(ledger), flush=True)


def select():
    ledger, forms, log = [], {}, []
    for key in KEYS:
        calibrate(key, ledger, forms, log)
        write("swift_fit", log)
        write("swift_val_books", ledger)
    tab = pd.DataFrame(ledger)
    assert (
        tab.groupby("name").book.nunique().eq(8).all()
        and not tab.duplicated(["name", "book"]).any()
    )
    avg = tab.groupby(["name", *Config.__annotations__], as_index=False)[
        ["reward", "complete", "fraction", "tokens", "words"]
    ].mean()
    write("swift_val", avg.to_dict("records"))
    mapping = {k: v for ch in (*KEYS, "either") for k, v in choose(avg, ch).items()}
    keep = {k: v for k, v in forms.items() if k in mapping.values()}
    PLAN.write_text(json.dumps(dict(plan=mapping, forms=keep), indent=2, sort_keys=True) + "\n")
    print(mapping["either_best"], mapping["either_efficient"], flush=True)


def chosen():
    load = json.loads(PLAN.read_bytes())
    specs = {k: Config(**v) for k, v in load["forms"].items()}
    if not all(k == v.name for k, v in specs.items()):
        raise ValueError("Corrupt names")
    return load["plan"], specs


if __name__ == "__main__":
    if sys.argv[1:] == ["select"]:
        select()
    else:
        raise ValueError("Use select")
