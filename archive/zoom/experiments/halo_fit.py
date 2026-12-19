"""Condition on earlier free choices. No model is fitted against a decision-panel label."""

import gc
import json
from hashlib import sha256

import numpy as np
from catboost import CatBoost

from src.address_kernel import kernel
from src.beacon import locate, require
from src.data import CACHE
from src.halo import LIMIT, VIEWS, combine, solve
from src.nearby_model import prob
from src.velocity_store import check_seals

from .common import write
from .nearby_compare import get, records
from .nearby_data import BANK, file_digest, shrink, training
from .nearby_fit import fit

HOME = CACHE / "halo"


def focused(panel, d):
    require(panel in ("tune", "check", "test", "adv"), "Unknown paragraph collection")
    y = d.y
    i, j = np.arange(len(y["question"])), locate(y)
    if panel == "tune":
        rows = i
    else:
        with np.load(CACHE / "checks" / f"{panel}-input.npz") as f:
            rows = f["rows"]
    with np.load(BANK / f"{panel}_posterior_main.npz") as f:
        ids = f["ids"][rows]
        require(np.array_equal(ids, d.streams.addresses), "Different order of texts")
        x, p = shrink(f["logit"], f["ptr"], rows * 8 + j)
    keep = y["head"][i, j]
    lengths = np.diff(p)
    require(np.array_equal(lengths, y["lengths"][i, j]), "Different logit widths")
    # Verify the six opening observations for every quotation, including the competitors' gap.
    span = keep[:, :2].astype(int)
    out = np.empty_like(keep)
    for k in range(0, len(i), 128):
        b = i[k : k + 128]
        r = np.arange(lengths[b].max())
        a = p[b, None] + np.minimum(lengths[b, None] - 1, r)
        out[b] = kernel().anchors(x[a], lengths[b], LIMIT)
    require(np.max(np.abs(out - keep)) < 1e-8, "A new first answer")
    return x, p, span, rows, ids


def extra(panel, d):
    x, p, span, rows, ids = focused(panel, d)
    heads = []
    for head in ("qlocal", "qflow"):
        with np.load(BANK / f"{panel}_{head}_anchors.npz") as f:
            require(np.array_equal(ids, f["ids"][rows]), "Second location changed")
            heads.append(f["raw"][rows])
    separate = solve(x, p, span)
    return combine(d.y, separate, *heads), (x, p, span)


def model(name):
    require(name in VIEWS, "Missing forecast")
    t = json.loads((HOME / "inventory.json").read_bytes())
    f = HOME / (name + ".cbm")
    require(set(t) == set(VIEWS) and file_digest(f) == t[name], "Unknown predictor")
    return CatBoost().load_model(str(f))


def forecast(x, features):
    out = dict(word=x.values["shortfall"], repair=x.values["repair"])
    for k in VIEWS:
        out[k] = prob(model(k), np.column_stack((x.shared, features[k])))
    return out


def main():
    check_seals("HALO-PLAN", "HALO-FIT-CODE", "NEARBY-FIT", "NEARBY-FIT-CODE", "NEARBY-CHECK-CODE")
    HOME.mkdir(exist_ok=True, parents=True)
    d = training()
    new, _ = extra("tune", d)
    x = get("field").observe(d.y, d.streams)
    use = d.source[np.arange(x.n), x.leader]
    goal = d.shortfall[use]
    base = x.shared[use]
    require(
        len(use) == 9792
        and int(
            next(q for q in records("fit") if q["target"] == "shortfall" and q["view"] == "field")[
                "rows"
            ]
        )
        == len(goal),
        "Changed supervision",
    )
    out = []
    seal = {}
    for k in VIEWS:
        a = np.column_stack((base, new[k][use]))
        h = sha256(a.tobytes() + goal.tobytes()).hexdigest()
        trained = fit(a, goal, "shortfall", HOME / (k + ".cbm"))
        seal[k] = trained["sha"]
        result = dict(
            view=k,
            n=len(goal),
            inputs=a.shape[1],
            added=new[k].shape[1],
            label=goal.mean(),
            training=h,
            source=d.digest,
            **trained,
        )
        out.append(result)
        print(k, result["inputs"], round(result["seconds"], 3), flush=True)
        del a
        gc.collect()
    dest = HOME / "inventory.json"
    dest.write_text(json.dumps(seal, sort_keys=True, indent=2) + "\n")
    for k in VIEWS:
        model(k)
    write("halo_fit", [dict(**r, inventory=file_digest(dest)) for r in out])
    print("verified", len(out), "fits", sum(q["bytes"] for q in out), "bytes")


if __name__ == "__main__":
    main()
