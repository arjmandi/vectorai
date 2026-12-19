"""Choose on previous development papers. No access to new test targets."""

import itertools
import json
from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import LCSseq

from src.data import OUT
from src.overview import tokens
from src.path_regression import gram, ridge

from .alignment_graph import read_case
from .common import write
from .ladder_data import VALID
from .ladder_views import sheets

PICK = OUT / "alignment.json"
WEIGHTS = [
    (1.0, 1.0, 1.0),
    *[(a, 1.0, c) for a, c in itertools.product((0.6, 1.0, 1.6), repeat=2) if a != 1.0 or c != 1.0],
]
TERM = (
    "old_absolute",
    "old_relative",
    "old_center",
    "old_ranking",
    "whole_point",
    "whole_centered",
    "quotes",
)
COUNT = (
    "scalar_sum",
    "scalar_max",
    "scalar_euclidean",
    "scalar_root",
    "scalar_direct_1_sum",
    "scalar_count_0_sum",
    "scalar_direct_0_euclidean",
    "scalar_count_1_euclidean",
)
FIXED = ("prior_4", "prior_8", "prior_16", "prior_32")
FAMILY = ("area_4", "area_8", "area_16", "area_32")
EARLY = (
    "area_fix_length",
    "area_fix_estimated",
    "area_fix_unit",
    "change_fix_length",
    "change_fix_estimated",
    "change_fix_unit",
)
DIRECT = TERM + COUNT
FEATURES = {
    "standard": TERM,
    "direct": DIRECT,
    "fixed": DIRECT + FIXED,
    "location": DIRECT + FAMILY,
    "change": DIRECT + tuple(v.replace("area", "change") for v in FAMILY),
    "early": DIRECT + EARLY,
    "all": DIRECT
    + FIXED
    + FAMILY
    + EARLY
    + ("change_8", "change_32", "area_temp_0.35", "change_temp_0.35"),
    "broken": DIRECT + ("area_permuted", "area_reversed", "change_permuted", "change_reversed"),
}
KEYS = tuple(dict.fromkeys(x for f in FEATURES.values() for x in f))
PENALTY = (0.005, 0.025, 0.125, 0.5, 2.0)
SCHEMES = ("independent", "uniform", "likely", "narrow")


def utility(levels, seq, reference):
    result = []
    for group, r in zip(levels, reference, strict=True):
        each = []
        for items in group:
            y = [w for h in items for w in seq[h]]
            each.append(2 * LCSseq.similarity(y, r) / max(1, len(y) + len(r)))
        result.append(np.array(each, "d"))
    return result


@dataclass
class Study:
    graph: object
    values: dict
    y: list
    fold: int

    def choose(self, scores, free=False):
        idx = self.graph.paths.best(scores, free)
        return [v[t] for v, t in zip(self.y, idx, strict=True)]

    def design(self, keys=KEYS):
        return [np.stack([self.values[k][i] for k in keys], 1) for i in range(3)]


def read():
    for part in VALID:
        for doc in sheets(part):
            g, n, x = read_case(part, doc.i, doc.identifier)
            seq = [tokens(s) for s in doc.sentences]
            assert np.array_equal(n, list(map(len, seq)))
            yield Study(g, x, utility(g.levels, seq, doc.target), doc.i % 4)


def category(key):
    if key.startswith("scalar_"):
        return "scalar"
    if key.startswith("prior_"):
        return "stationary"
    if key.endswith(("_reversed", "_permuted")):
        return "disrupted"
    if "_fix_" in key:
        return "cut"
    if key.startswith(("area_", "change_")):
        return "maps"
    return "state"


def design(values, spec):
    if "coef" in spec:
        coeff = spec["coef"]
        return [
            np.stack([values[k][i] for k in spec["inputs"]], 1) @ np.array(coeff[i])
            for i in range(3)
        ]

    def score(sub):
        return [x * w for w, x in zip(sub["weights"], values[sub["primary"]], strict=True)]

    y = score(spec)
    if "second" in spec:
        mix = spec["fraction"]
        y = [(1.0 - mix) * a + mix * b for a, b in zip(y, score(spec["second"]), strict=True)]
    return y


def trace(means, kind, config, free=False):
    a, b, c = np.array(means)
    return dict(
        model=kind,
        independent=free,
        score=(a + b + c) / 3,
        short=a,
        medium=b,
        long=c,
        config=config,
    )


def simple(cases, report, free=False):
    groups = ("scalar", "stationary", "disrupted", "cut", "maps", "state")
    winners = {}
    for cat in groups:
        keys = [key for key in cases[0].values if category(key) == cat]
        best = None
        for key in keys:
            weights = WEIGHTS[:1] if free else WEIGHTS
            sums = np.zeros((len(weights), 3))
            for s in cases:
                p = s.graph.paths
                a, b, c = s.values[key]
                if free:
                    sums[0] += s.choose([a, b, c], True)
                    continue
                left = np.where(p.left, a[:, None], -np.inf)
                right = np.where(p.right, c[None, :], -np.inf)
                i = left.argmax(0)
                j = right.argmax(1)
                v = (np.asarray(weights) @ np.stack([left.max(0), b, right.max(1)])).argmax(1)
                sums += np.stack([s.y[0][i[v]], s.y[1][v], s.y[2][j[v]]], 1)
            for w, y in zip(weights, sums / len(cases), strict=True):
                spec = {"primary": key, "weights": w}
                row = trace(y, cat, spec, free)
                report.append(row)
                if best is None or row["score"] > best["score"]:
                    best = row
        winners[cat] = best
    for cat in groups:
        if cat == "state":
            continue
        row = None
        for value in (0.1, 0.25, 0.5, 0.75):
            spec = {
                **winners["state"]["config"],
                "second": winners[cat]["config"],
                "fraction": value,
            }
            y = np.mean([s.choose(design(s.values, spec), free) for s in cases], 0)
            r = trace(y, "mix_" + cat, spec, free)
            report.append(r)
            if row is None or r["score"] > row["score"]:
                row = r
        winners["mix_" + cat] = row

    def bestof(items):
        return max((winners[k] for k in items), key=lambda q: q["score"])

    winners["main_direct"] = bestof(
        ["scalar", "cut", "stationary", "state", "mix_scalar", "mix_cut", "mix_stationary"]
    )
    winners["main_field"] = bestof(["maps", "mix_maps"])
    return winners


def blocks(cases, name):
    out = []
    for s in cases:
        energy = None
        if name in ("likely", "narrow"):
            energy = [z * (38 if name == "likely" else 115) for z in s.values["all_states"]]
        out.append(gram(s.graph.paths, s.design(), s.y, energy, name == "independent"))
    return np.stack(out)


def calibrated(cases, report):
    folds = np.array([s.fold for s in cases])
    best = {}
    for scheme in SCHEMES:
        cov = blocks(cases, scheme)
        print("calibrate", scheme, len(cov), flush=True)
        for group, keys in FEATURES.items():
            pos = np.array([KEYS.index(k) for k in keys])
            ix = np.r_[np.concatenate([pos + i * len(KEYS) for i in range(3)]), cov.shape[1] - 1]
            gram_local = cov[:, ix][:, :, ix]
            for strength in PENALTY:

                def train(skip, gram_local=gram_local, strength=strength):
                    return ridge(gram_local[folds != skip].mean(0), strength).reshape(3, -1)

                predictors = np.stack([train(o) for o in range(4)])
                scores = []
                for s in cases:
                    x = predictors[s.fold]
                    scores.append(s.choose([v @ w for v, w in zip(s.design(keys), x, strict=True)]))
                spec = dict(inputs=keys, coef=train(-1).tolist(), loss=scheme, penalty=strength)
                r = trace(np.mean(scores, 0), "cal_" + group, spec)
                report.append(r)
                tag = "cal_" + group
                if tag not in best or r["score"] > best[tag]["score"]:
                    best[tag] = r
    for name, pool in [
        ("select_direct", ("standard", "direct", "early", "fixed")),
        ("select_field", ("location", "change", "all")),
    ]:
        best[name] = max((best["cal_" + k] for k in pool), key=lambda q: q["score"])
    return best


def main():
    report = []
    cases = list(read())
    assert len(cases) == 384
    print("read", len(cases), flush=True)
    choice = simple(cases, report)
    for k in ("main_direct", "main_field"):
        print(k, choice[k], flush=True)
    free = simple(cases, report, True)
    choice.update({k + "_free": v for k, v in free.items()})
    choice.update(calibrated(cases, report))
    for k, options in [
        ("direct", ("main_direct", "select_direct")),
        ("field", ("main_field", "select_field")),
        ("selected", ("main_direct", "main_field", "select_direct", "select_field")),
    ]:
        choice[k] = max((choice[key] for key in options), key=lambda z: z["score"])
    labels = []
    for name, r in choice.items():
        spec = r["config"]
        label = {k: r[k] for k in r if k != "config"}
        labels.append(
            dict(
                name=name,
                **label,
                rule=spec.get("primary", spec.get("loss")),
                blend=spec.get("fraction", 0.0),
                penalty=spec.get("penalty", 0.0),
            )
        )
    write("alignment_validation", labels)
    rows = []
    for r in report:
        s = r["config"]
        rows.append(
            dict(
                **{k: r[k] for k in r if k != "config"},
                primary=s.get("primary", s.get("loss")),
                weights="/".join(map(str, s.get("weights", []))),
                extra=s.get("second", {}).get("primary", ""),
                fraction=s.get("fraction", 0),
                penalty=s.get("penalty", 0),
            )
        )
    write("alignment_grid", rows)
    PICK.write_text(
        json.dumps({k: v["config"] for k, v in choice.items()}, sort_keys=True, indent=2) + "\n"
    )
    for row in labels[-6:]:
        print(row, flush=True)


if __name__ == "__main__":
    main()
