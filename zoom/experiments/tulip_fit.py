"""Train regional and conditional predictors only on fitting books. No unseen labels."""

import json
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from src.azalea_model import base_features, teach
from src.guten_clauses import describe
from src.guten_clauses import inputs as geometry
from src.guten_estimate import TARGETS, Examples, candidates, train
from src.guten_features import feature_rows
from src.magnolia_model import interval_input, regional_input
from src.petal import check
from src.tulip import HOME, digest
from src.tulip_model import LEVELS, METHODS, REGIONS, Schedule, intervals, regional_example
from src.tulip_read import inventory, read, reopen
from src.velocity_store import check_seals

from .common import write
from .guten_enroll import stored, target_file
from .magnolia_fit import sources as original
from .rooted_data import tab

FIT = HOME / "profiles.json"
BASELINE = "tangent"


def sources(split):
    check_seals(
        "TULIP-SIGNAL-PLAN",
        "TULIP-FIT-PLAN",
        "TULIP-SIGNAL-CODE",
        "TULIP-MODEL-CODE",
        "TULIP-READ-CODE",
        "TULIP-FIT-CODE",
        "TULIP-READ-" + split.upper(),
        "TULIP-INPUTS-" + split.upper(),
    )
    for data, src, obs in zip(
        original(split), inventory(split), read("read_" + split), strict=True
    ):
        m, _, z, *_ = data
        check(m["book"] == src["book"] and m["input"] == src["input"] and m["split"] == split)
        check(int(obs["changed"]) == 0 and float(obs["max_all"]) == 0)
        yield data, Schedule(*reopen(src, obs)).aligned(z), obs


def baseline(data):
    _, d, z, v, slot, _, _, _, word, ll = data
    return regional_input(z, d, v, slot, word, ll, BASELINE, feature_rows(d))


def catalogue(data, base, rows, cols):
    _, d, z, v, slot, questions, _, guard, word, _ = data
    clauses = describe(*base, questions, d, rows, cols, "reply")
    standard = base_features(clauses, guard, questions, rows)
    return interval_input(clauses, rows, cols, slot, z, v, word, BASELINE, standard)


@dataclass
class Material:
    layout: Schedule
    slot: np.ndarray
    question: np.ndarray
    col: np.ndarray
    ref: np.ndarray
    clauses: object
    features: object
    d: dict
    y: object


def collect():
    check_seals("GUTEN-LEARNING")
    records = []
    for j, ((data, s, obs), ref) in enumerate(
        zip(sources("train"), tab("guten_learning"), strict=True)
    ):
        m, d, _, _, slot, _, shelf, *_ = data
        check(m["book"] == ref["book"] and digest(target_file(m)) == ref["sha"])
        y = stored(m)
        earlier = baseline(data)
        present, offset, _ = y.events(d, earlier.anchor)
        rows, cols = np.nonzero(present)
        actual = (offset + np.floor(earlier.anchor).astype("i")[:, :, None])[rows, cols]
        clauses = catalogue(data, geometry(shelf), rows, cols)
        request = {k: d[k] for k in ("left", "right", "parent")}
        check(np.array_equal(y.events(request, earlier.anchor)[0], present))
        records.append(Material(s, slot, rows, cols, actual, clauses, earlier, request, y))
        print("prepared", j + 1, m["book"], len(rows), len(clauses.x), obs["prompts"], flush=True)
    return records


def build(rows, k):
    tasks = {j: [] for j in (*TARGETS, "extent")} if k in REGIONS else {"extent": []}
    for b in rows:
        measured = b.layout.expose(LEVELS[k])
        if k in REGIONS:
            x = regional_example(b.features, b.slot, measured, k)
            z, present, _ = candidates(x, b.y, b.d)
            check(
                all(
                    np.array_equal(a, c)
                    for a, c in zip(np.nonzero(present), (b.question, b.col), strict=True)
                )
            )
            for key in TARGETS:
                tasks[key].append(z[key])
        proposal = intervals(b.clauses, b.question, b.col, b.slot, measured, k)
        tasks["extent"].append(teach(proposal, b.ref, "exact"))
    return tasks


class Model:
    def __init__(self):
        import lightgbm as lgb

        check_seals("TULIP-FITTED", "TULIP-FIT-CODE")
        check(digest(FIT) == read("fit")[0]["sha"])
        self.estimators = {}
        for name, value in json.loads(FIT.read_bytes()).items():
            self.estimators[name] = (tuple(value["names"]), lgb.Booster(model_str=value["model"]))

    def predict(self, k, key, x):
        names, net = self.estimators[k + "_" + key]
        check(names == x.names and np.isfinite(x.x).all())
        out = net.predict(x.x.reshape(-1, len(names)), raw_score=True, num_threads=1)
        check(np.isfinite(out).all())
        return out.reshape(x.x.shape[:-1])


def main():
    start = clock()
    records = collect()
    split = clock()
    params = {}
    memo = []
    for k in METHODS:
        step = clock()
        tasks = build(records, k)
        prep = clock() - step
        for key in list(tasks):
            data = Examples.join(tasks.pop(key))
            model, stat = train(data, key)
            params[k + "_" + key] = dict(names=data.names, model=model.model_to_string())
            memo.append(
                dict(
                    method=k,
                    target=key,
                    acquisition=LEVELS[k],
                    features_elapsed=prep if key == ("middle" if k in REGIONS else "extent") else 0,
                    **stat,
                )
            )
            print(
                "trained",
                k,
                key,
                len(data.x),
                len(data.names),
                round(stat["loss"], 6),
                round(clock() - start, 2),
                flush=True,
            )
            del data, model
        del tasks
    check(len(memo) == len(params) == 22)
    tmp = FIT.with_suffix(".stage")
    tmp.write_text(json.dumps(params, allow_nan=False))
    tmp.replace(FIT)
    stats = dict(
        sha=digest(FIT),
        bytes=FIT.stat().st_size,
        preparation=split - start,
        total=clock() - start,
        models=len(params),
    )
    write("tulip_models", memo)
    write("tulip_fit", [stats])
    print("verified", stats, flush=True)


if __name__ == "__main__":
    main()
