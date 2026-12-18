"""Apply a frozen response selector on test inputs. Evaluation labels stay sealed."""

import json
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.poppy_learn import MODEL_SHAPE
from src.poppy_store import graph, inventory, read
from src.poppy_value import ORDER, evaluate, filename, layout, transform
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write
from .poppy_fit import MODEL, store


def main():
    import lightgbm as lgb

    check_seals(
        "POPPY-FIT-PLAN",
        "POPPY-FITTED",
        "POPPY-FIT-CODE",
        "POPPY-VALUE-CODE",
        "POPPY-LEARN-CODE",
        "POPPY-PREDICT-CODE",
        "POPPY-SELECTED",
    )
    check(digest(MODEL) == read("fit")[0]["sha"])
    raw = json.loads(MODEL.read_bytes())
    models = {k: lgb.Booster(model_str=v) for k, v in raw["models"].items()}
    test = inventory("test")
    check(not {r["book"] for r in test}.intersection(r["book"] for r in inventory("val")))
    rows = []
    for r in test:
        a, names, fields, x = graph(r)
        check(fields == tuple(raw["fields"]))
        mapping = layout(fields)
        result = np.full((len(x), *MODEL_SHAPE), np.nan)
        start = clock()
        for h, k in enumerate(ORDER):
            features = transform(x, fields, a.sizes, k, mapping)
            for u in range(4):
                result[:, h, :, u // 2, u % 2] = evaluate(models[filename(k, u)], features)
        out = store(r, result, -1, clock() - start)
        rows.append(out)
        print(len(rows), r["book"], len(x), round(out["seconds"], 3), flush=True)
    write("poppy_test_predictions", rows)
    print("verified", len(rows), sum(int(r["nodes"]) for r in rows))


if __name__ == "__main__":
    main()
