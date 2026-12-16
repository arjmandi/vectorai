"""Training-only audit of linking phrases, out-of-fold requests and three fits."""

import re
import sys
import time

import numpy as np
from catboost import CatBoostClassifier, Pool

from src.edge_data import digest
from src.fragment_rank import marks, sample
from src.rooted_features import PAIRS, SEED, TYPES, patterns
from src.subjects import norm
from src.vertex_data import titles

from .common import write
from .rooted_data import MODELS, checks, files, load, read, store, tab
from .volume_data import gold


def audit(eligible):
    """Report only aggregate counts for four-source *training* questions."""
    import pyarrow.parquet as pq

    from .hop_data import FILES, HOME, split_context

    if len(eligible) != 1643:
        raise ValueError("Wrong question population")
    matched = set()
    counts = np.zeros((4, 5), int)
    for name, item in sorted(FILES.items()):
        if not name.endswith(".parquet"):
            continue
        path = HOME / name
        if digest(path) != item["sha256"]:
            raise ValueError("Changed training source")
        data = pq.read_table(
            path, columns=["question", "number_of_hops", "keywords", "context"], use_threads=False
        )
        for i, q in enumerate(data["question"].to_pylist()):
            if q not in eligible or data["number_of_hops"][i].as_py() != 4:
                continue
            if q in matched:
                raise ValueError("Duplicate training request")
            matched.add(q)
            keys = [
                norm(re.sub(r"^\s*\d+\s*:\s*", "", s))
                for s in data["keywords"][i].as_py().splitlines()
            ]
            p = list(map(norm, split_context(data["context"][i].as_py(), 4)))
            if len(keys) != 4 or not all(keys):
                raise ValueError("Wrong linking terms")
            for j, k in enumerate(keys):
                counts[j] += [
                    k in norm(q),
                    k in p[j],
                    j > 0 and k in p[j - 1],
                    any(k in t for t in p[:j]),
                    all(k in t for t in p),
                ]
    if len(matched) != 428:
        raise ValueError("Missing training requests")
    return [
        dict(step=i + 1, n=len(matched), question=a, own=b, previous=c, earlier=d, every=e)
        for i, (a, b, c, d, e) in enumerate(counts)
    ]


def training():
    checks("PLAN", "TRAIN")
    eligible = set()
    logs = []
    before = []
    for b, item in files("train").items():
        t = time.perf_counter()
        x = load(b, item)
        eligible.update(x.qs)
        keep, hit, h = marks(gold(b), x.ids)
        k = hit.sum(1)
        keys = np.array([PAIRS.index((int(a), int(c))) for a, c in zip(h, k, strict=True)], "i")
        masks = patterns(hit[:, :3])
        for depth in (1, 3, 8, 16, 32, 128, 512):
            for count in (0, 1, 2, 3, 4):
                sel = (h == count) if count else np.ones(len(h), bool)
                got = hit[sel, :depth].sum(1)
                before.append(
                    dict(
                        book=b,
                        h=count,
                        depth=depth,
                        n=sel.sum(),
                        any=(got > 0).sum(),
                        full=(got == h[sel]).sum(),
                        found=got.sum(),
                        needed=h[sel].sum(),
                    )
                )
        q = x.summary()
        word = x.words()
        rows, col, weights = sample(hit[:, 3:], SEED + b, head=32, tail=32)
        y = hit[rows, col + 3].astype("i")
        obs = x.sample(q, word, keep[rows], col)
        base = obs.features("conditioned", masks[rows])
        a = obs.local.shape[1]
        z = a + obs.pairs.shape[1]
        np.testing.assert_array_equal(base[:, :a], obs.features("local"))
        np.testing.assert_array_equal(base[:, :z], obs.features("pairs"))
        v = store(f"learn-{b}", dict(x=base, count=q[keep], pair=keys, y=y, w=weights))
        logs.append(
            dict(
                book=b,
                n=len(x.qs),
                unique=len(keep),
                examples=len(rows),
                positive=y.sum(),
                local=a,
                pairs=z,
                conditioned=base.shape[1],
                count=q.shape[1],
                seconds=time.perf_counter() - t,
                sha256=v,
            )
        )
        print("train", b, len(keep), len(rows), y.sum(), round(logs[-1]["seconds"], 3), flush=True)
        del word, base, obs
    if sum(t["unique"] for t in logs) != 1633:
        raise ValueError("Unexpected fitting sample")
    write("rooted_terms", audit(eligible))
    write("rooted_examples", logs)
    write("rooted_before", before)


def load_train(rows):
    if [int(v["book"]) for v in rows] != list(titles("train")):
        raise ValueError("Check sample split")
    for mode in ("count", *TYPES):
        if len(set(v[mode] for v in rows)) != 1:
            raise ValueError("Unequal widths")
    frames = [read("learn-" + v["book"], v["sha256"]) for v in rows]
    return {k: np.concatenate([a[k] for a in frames]) for k in frames[0]}


def fit():
    checks("PLAN", "TRAIN", "EXAMPLES")
    rows = tab("rooted_examples")
    src = load_train(rows)
    MODELS.mkdir(parents=True, exist_ok=True)
    output = []
    for kind in ("count", *TYPES):
        start = time.perf_counter()
        multi = kind == "count"
        width = int(rows[0][kind])
        x = src["count"] if multi else src["x"][:, :width]
        y = src["pair"] if multi else src["y"]
        w = None if multi else src["w"]
        if x.shape != (len(y), width) or not np.isfinite(x).all():
            raise ValueError("Invalid fitting array")
        model = CatBoostClassifier(
            iterations=125 if multi else 175,
            depth=4 if multi else 6,
            learning_rate=0.08 if multi else 0.085,
            l2_leaf_reg=3,
            thread_count=1,
            loss_function="MultiClass" if multi else "Logloss",
            random_seed=SEED,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(Pool(x, label=y, weight=w, thread_count=1))
        file = MODELS / f"{kind}.cbm"
        model.save_model(str(file))
        out = dict(
            method=kind,
            width=width,
            n=len(y),
            classes=len(model.classes_),
            seconds=time.perf_counter() - start,
            bytes=file.stat().st_size,
            sha256=digest(file),
        )
        output.append(out)
        print("fit", kind, width, len(y), out["seconds"], flush=True)
        del model
    write("rooted_fits", output)


if __name__ == "__main__":
    {"examples": training, "fit": fit}[sys.argv[1]]()
