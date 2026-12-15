"""Development selection for graph scoring, including a strong direct comparison."""

import json
from dataclasses import dataclass

import numpy as np

from src.data import OUT
from src.revision import CONTROLS, PROJECTED, changes, combine, grade, price

from .common import write
from .edit_build import labeled
from .edit_fit import EDGES, NODES
from .edit_scores import predictions
from .ladder_data import VALID
from .ladder_views import LEVELS

SETTINGS = OUT / "edit-selection.json"
BASIS = OUT / "edit-limits.json"
WEIGHTS = [(1.0, 1.0, 1.0), (0.8, 1.0, 1.0), (1.6, 1.0, 1.0), (2.4, 1.0, 1.0), (1.45, 1.15, 1.55)]
LIMIT = (0.0025, 0.005, 0.01, 0.02, 0.04, 0.08)
FAMILIES = {
    "state": ["word", *NODES, "ensemble"],
    "raw": [f"{k}.{mode}" for k in EDGES for mode in CONTROLS],
    "field": [f"{k}.{mode}" for k in EDGES for mode in PROJECTED],
}


@dataclass
class Proposal:
    record: object
    forecasts: dict
    values: dict

    @classmethod
    def from_scores(cls, row, raw):
        bank = {k: raw[k] for k in NODES}
        bank["ensemble"] = [np.mean([raw[k][j] for k in NODES], axis=0) for j in range(3)]
        bank["word"] = [z.x[:, 0].astype("d") for z in row.states]
        for name in EDGES:
            for z, d in zip(row.states, raw[name], strict=True):
                for k, v in grade(z, d).items():
                    bank.setdefault(name + "." + k, []).append(v)
        return cls(row, raw, bank)

    def estimate(self, spec):
        s = self.values[spec["name"]]
        if "add" in spec:
            s = combine(s, self.values[spec["add"]], spec["mix"])
        return s

    def choose(self, spec):
        return price(self.record.paths, self.estimate(spec), spec["weights"], spec["free"])

    def limit(self, param):
        v = changes(
            self.record.states,
            self.values[param["center"]],
            self.forecasts[param["head"]],
            param["radii"],
            param["factor"],
        )
        return price(self.record.paths, v, param["weights"])


def outcome(cases, choose):
    table = []
    for p, y in cases:
        path = choose(p)
        table.append([v[h] for v, h in zip(y, path, strict=True)])
    scores = np.mean(table, axis=0)
    return dict(macro=float(scores.mean()), **dict(zip(LEVELS, scores.tolist(), strict=True)))


def read():
    for part in VALID:
        for (row, y), (ident, f) in zip(labeled([part]), predictions(part), strict=True):
            if row.identifier != ident:
                raise ValueError("Check paper identities")
            yield Proposal.from_scores(row, f), y


def decide(cases):
    stats = []
    catalog = {}

    def test(name, method, free, add=None, mix=None):
        for i, w in enumerate(WEIGHTS[:1] if free else WEIGHTS):
            spec = dict(name=name, weights=w, free=free)
            if add:
                spec.update(add=add, mix=mix)
            key = f"{method}-{len(stats)}"
            result = outcome(cases, lambda p, spec=spec: p.choose(spec))
            stats.append(
                dict(
                    id=key,
                    family=method,
                    main=name,
                    add=add or "",
                    mix=mix or 0.0,
                    free=free,
                    weight=i,
                    **result,
                )
            )
            catalog[key] = spec

    def best(kinds, free, exclude_word=False):
        candidates = [
            r
            for r in stats
            if r["family"] in kinds
            and r["free"] == free
            and (not exclude_word or r["main"] != "word")
        ]
        return max(candidates, key=lambda r: r["macro"])

    leaders = {}
    for free in (False, True):
        for family, names in FAMILIES.items():
            for n in names:
                test(n, family, free)
        point = best(["state"], free, True)
        for family in ("raw", "field"):
            edge = best([family], free)
            for mix in (0.25, 0.5, 0.75):
                test(point["main"], "mix_" + family, free, edge["main"], mix)
        for arm, kinds in [
            ("state", ["state"]),
            ("raw", ["raw"]),
            ("field", ["field"]),
            ("direct", ["state", "raw", "mix_raw"]),
            ("projection", ["field", "mix_field"]),
            ("selected", ["state", "raw", "field", "mix_raw", "mix_field"]),
        ]:
            label = arm + ("_free" if free else "")
            leader = best(kinds, free)
            leaders[label] = catalog[leader["id"]]
            print(label, leader, flush=True)
    # Isolate access to other edges from the numerical treatment of those
    # very same observations, with the same weights and candidate paths.
    spec = leaders["field"]
    obs = spec["name"].split(".")[0]
    for mode in (*CONTROLS, *PROJECTED):
        leaders["matched_" + mode] = dict(spec, name=obs + "." + mode)
    for k in (*NODES, "ensemble", "word"):
        leaders["fixed_" + k] = dict(name=k, weights=WEIGHTS[0], free=False)
    leaders["same_free"] = dict(leaders["selected"], free=True)
    write("edit_validation", stats)
    SETTINGS.write_text(json.dumps(leaders, indent=2) + "\n")
    return leaders, best(["state"], False, True)


def bounds(cases, leaders, point):
    center = point["main"]
    spec = leaders["field"]
    head, kind = spec["name"].split(".")
    factor = 0.0 if kind == "limit" else 6.0
    stats = []
    for r in LIMIT:
        for w in WEIGHTS:
            param = dict(head=head, center=center, factor=factor, weights=w, radii=[r] * 3)
            metrics = outcome(cases, lambda p, param=param: p.limit(param))
            stats.append(dict(radius=r, w=WEIGHTS.index(w), **metrics))
    write("edit_limits_validation", stats)
    winner = max(stats, key=lambda r: r["macro"])
    # Also test the smallest correction radius within 0.1 point of this best policy.
    close = [r for r in stats if r["macro"] >= winner["macro"] - 0.001]
    compact = min(close, key=lambda r: (r["radius"], -r["macro"]))

    def config(r):
        return dict(
            head=head,
            center=center,
            factor=factor,
            weights=WEIGHTS[r["w"]],
            radii=[r["radius"]] * 3,
        )

    plan = dict(
        best=config(winner),
        compact=config(compact),
        grid=[dict(config(compact), radii=[x] * 3) for x in LIMIT],
    )
    print("Bounded", winner, compact, flush=True)
    BASIS.write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    dev = list(read())
    assert len(dev) == 384
    settings, primary = decide(dev)
    bounds(dev, settings, primary)
