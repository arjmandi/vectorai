"""Vary the number of proposed addresses independently of the visible depth."""

import json
import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT

from .common import write
from .hop_data import HOME, chapter, titles
from .hop_eval import compare, order
from .hop_fit import fit
from .topic_rank import design, frame, model_path

CHOICE = OUT / "hop_depth.json"
ARMS = ("base", "topic", "feedback")


def net(limit, arm):
    if limit == 64:
        return model_path("hop", "mixed", arm)
    return HOME / f"wide-{limit}-{arm}.cbm"


def train(limit):
    train = titles("train")
    rows = []
    for arm in ARMS:
        now = time.perf_counter()
        examples = []
        target = []
        for j in train:
            idx, b, v, y = design(j, "mixed", "hop", depth=limit)
            a = frame(b, v, arm, j)
            examples.append(a.reshape(idx.size, -1))
            target.append(y.ravel())
        x = np.concatenate(examples)
        y = np.concatenate(target)
        del examples
        model = fit(x, y)
        model.save_model(str(net(limit, arm)))
        rows.append(
            dict(
                limit=limit,
                arm=arm,
                n=len(x),
                positive=int(y.sum()),
                features=x.shape[1],
                seconds=time.perf_counter() - now,
            )
        )
        print(rows[-1], flush=True)
        del x
    write(f"hop_depth_{limit}_fit", rows)


def score(limit):
    nets = {arm: CatBoostClassifier().load_model(str(net(limit, arm))) for arm in ARMS}
    rows = []
    for j in titles("val") + titles("test"):
        start = time.perf_counter()
        idx, b, v, _ = design(j, "mixed", "hop", depth=limit)
        make = time.perf_counter() - start
        vals = {}
        for arm, model in nets.items():
            t = time.perf_counter()
            feats = frame(b, v, arm, j)
            raw = model.predict(
                feats.reshape(idx.size, -1), prediction_type="RawFormulaVal", thread_count=2
            )
            elapsed = time.perf_counter() - t
            vals[arm] = raw.reshape(idx.shape)
            rows.append(
                dict(
                    book=j,
                    limit=limit,
                    arm=arm,
                    questions=len(idx),
                    n=idx.size,
                    proposal_seconds=make,
                    scoring_seconds=elapsed,
                )
            )
        np.savez(HOME / f"wide-{limit}-{j}.npz", ids=idx, **vals)
    write(f"hop_depth_{limit}_score", rows)


def results(j):
    raw = {}
    for depth in (32, 64, 10000):
        with np.load(HOME / f"wide-{depth}-{j}.npz") as a:
            assert depth < 10000 or len(chapter(j)["docs"]) == a["ids"].shape[1]
            for arm in ARMS:
                for k in (32, 64, 96, 128, 10000):
                    if k > depth:
                        continue
                    d = "all" if depth == 10000 else str(depth)
                    tag = "all" if k == 10000 else str(k)
                    raw[f"fit{d}_{arm}_{tag}"] = order(a[arm][:, :k], a["ids"][:, :k])
    with np.load(HOME / f"package-{j}.npz") as x:
        for key in ("pure_nested", "pure_marginal", "links_soft"):
            raw[key] = x[key]
        for arm in ARMS:
            assert np.array_equal(x["mixed_" + arm], raw[f"fit64_{arm}_64"])
    return raw


def assess(split):
    if split == "val":
        r = compare("hop", split, "depth", extra=results)
        best = max((k for k in r.index if k.startswith("fit")), key=lambda k: r[k])
        CHOICE.write_text(json.dumps(dict(name=best, validation=float(r[best])), indent=2) + "\n")
    else:
        cfg = json.loads(CHOICE.read_bytes())
        keys = sorted(
            {cfg["name"], "fit32_topic_32", "fit64_topic_64", "fitall_topic_all", "pure_nested"}
        )
        compare("hop", split, "depth", extra=results, verify=keys)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job in ("val", "test"):
            assess(job)
        else:
            width = int(job)
            if width != 64:
                train(width)
            score(width)
