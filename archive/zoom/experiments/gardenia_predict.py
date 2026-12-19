"""Produce a score at every overlapping cell interval. No access to question labels."""

import json
import sys
from time import perf_counter as clock

import numpy as np
from scipy.special import expit, softmax

from src.gardenia_model import ESTIMATES, HEADS, MODES, estimates
from src.guten import check
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .gardenia_fit import FIT, stream
from .gardenia_read import HOME
from .rooted_data import tab


def file(m):
    return HOME / (m["book"] + "-forecast.npz")


def restore(m, r):
    p = file(m)
    check(r["book"] == m["book"] and r["input"] == m["input"] and digest(p) == r["sha"])
    with np.load(p) as z:
        a = dict(z)
    check(np.array_equal(a["names"], ESTIMATES))
    return a


class Forest:
    def __init__(self):
        import lightgbm as lgb

        check(digest(FIT) == tab("gardenia_fit")[0]["sha"])
        f = json.loads(FIT.read_bytes())
        self.entries = {
            name: (tuple(v["names"]), lgb.Booster(model_str=v["data"])) for name, v in f.items()
        }

    def predict(self, f, mode):
        x, names = f.choose(mode)
        answers = []
        for head in HEADS:
            labels, model = self.entries[mode + "_" + head]
            check(labels == names)
            answers.append(model.predict(x, raw_score=True, num_threads=1))
        check(np.isfinite(answers).all())
        return np.column_stack(answers)


def forecast(m, q, f, model):
    score = {k: q[k] for k in ("pairs", "ptr", "intervals", "limits")}
    score.update(names=np.array(ESTIMATES), raw=np.empty(len(q["value"])))
    summary = []
    begin = clock()
    for mode in MODES:
        t = clock()
        fields = model.predict(f, mode)
        score[mode + "_logits"] = fields
        matrix = np.empty((len(fields), len(ESTIMATES)))
        read = clock()
        info = []
        for j in range(len(q["ptr"]) - 1):
            sl = slice(*q["ptr"][j : j + 2])
            c, d, r = fields[sl].T
            score["raw"][sl] = softmax(q["value"][sl].astype("d"))
            matrix[sl], proof = estimates(q["pairs"][sl], expit(c), expit(d), r)
            info.extend(
                (i, v.gap, v.steps, v.faces, v.objective, np.count_nonzero(v.p))
                for i, v in enumerate(proof)
            )
        done = clock()
        check(np.isfinite(matrix).all() and np.isfinite(score["raw"]).all())
        score[mode] = matrix
        score[mode + "_detail"] = np.array(info)
        for k, name in enumerate(("flow", "joint")):
            ix, gap, steps, faces, objective, active = np.array(info[k::2]).T
            check((ix == k).all() and len(ix) == 30)
            summary.append(
                dict(
                    book=m["book"],
                    mode=mode,
                    projection=name,
                    questions=len(ix),
                    maximum=gap.max(),
                    max_steps=int(steps.max()),
                    steps=int(steps.sum()),
                    faces=int(faces.sum()),
                    distortion=objective.sum(),
                    support=int(active.sum()),
                    predict=read - t if not k else 0,
                    project=done - read if not k else 0,
                )
            )
    return score, summary, clock() - begin


def main(split):
    check(split in ("val", "test"))
    check_seals(
        "GARDENIA-FIT-PLAN",
        "GARDENIA-FIT-CODE",
        "GARDENIA-FLOW-PLAN",
        "GARDENIA-NUMBERS",
        "GARDENIA-FITTED",
        "GARDENIA-FORECAST-CODE",
    )
    model = Forest()
    info = []
    details = []
    t = clock()
    for j, (m, q, f) in enumerate(stream(split)):
        out, rows, elapsed = forecast(m, q, f, model)
        details.extend(rows)
        path = file(m)
        tmp = path.with_suffix(".stage.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(path)
        row = dict(
            book=m["book"],
            split=split,
            input=m["input"],
            n=len(out["ptr"]) - 1,
            apertures=len(out["pairs"]),
            inputs=len(f.keys),
            compute=elapsed,
            seconds=clock() - t,
            bytes=path.stat().st_size,
            sha=digest(path),
        )
        known = restore(m, row)
        check(all(np.array_equal(v, known[k]) for k, v in out.items()))
        info.append(row)
        print(
            split, j + 1, m["book"], round(elapsed, 3), max(v["maximum"] for v in rows), flush=True
        )
        t = clock()
    write("gardenia_" + split + "_forecasts", info)
    write("gardenia_" + split + "_numerics", details)
    print("verified", split, len(info), len(details))


if __name__ == "__main__":
    main(sys.argv[1])
