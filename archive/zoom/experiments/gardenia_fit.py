"""Train ordinary, cumulative and conditional predictors on the 24 fitting books."""

import json
from time import perf_counter as clock

import numpy as np

from src.gardenia_model import HEADS, MODES, Features, describe, target
from src.gardenia_read import geometry
from src.guten import check
from src.guten_estimate import Examples, train
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_fit import readings
from .common import write
from .gardenia_read import HOME, record
from .guten_enroll import stored, target_file
from .rooted_data import tab

FIT = HOME / "forest.json"


def stream(split):
    check_seals(
        "GARDENIA-FIT-PLAN",
        "GARDENIA-FIT-CODE",
        "GARDENIA-FLOW-CODE",
        "GARDENIA-" + split.upper() + "-CAPTURE",
        "GARDENIA-READ-CODE",
        "GARDENIA-CHECK-CODE",
        "AZALEA-CORE",
        "AZALEA-FIT-CODE",
        "AZALEA-WORD-CODE",
        "AZALEA-SCOPE-CODE",
        "GUTEN-FEATURES",
    )
    for x, r in zip(readings(split), tab("gardenia_" + split + "_capture"), strict=True):
        m, d, z, v, slot, questions, shelf, guard = x
        q = record(m, r)
        expected = geometry(shelf, guard, d)
        check(all(np.array_equal(q[k], t) for k, t in expected.items()))
        f = describe(x, q)
        yield m, q, f


def labels(q, marked):
    cdf = []
    point = []
    count = np.diff(q["ptr"])
    for j, spans in enumerate(marked):
        s = slice(*q["ptr"][j : j + 2])
        y, w = target(q["pairs"][s], q["intervals"][s], spans)
        cdf.append(y)
        point.append(w)
    return np.concatenate(cdf), np.concatenate(point), count


def collect():
    check_seals("GUTEN-LEARNING")
    xs = []
    ys = []
    points = []
    counts = []
    details = []
    for j, ((m, q, f), row) in enumerate(zip(stream("train"), tab("guten_learning"), strict=True)):
        check(m["book"] == row["book"] and digest(target_file(m)) == row["sha"])
        truth = stored(m).spans
        check(all(len(x) <= 1 for x in truth))
        y, w, count = labels(q, truth)
        check(np.all(np.add.reduceat(w, q["ptr"][:-1]) <= 1))
        if not xs:
            names = f.keys
            cut = f.cut
        check(f.keys == names and f.cut == cut and len(y) == len(f.x))
        # Verify that altering paid scores never changes bare measurements.
        if not j:
            x, r = next(iter(zip(readings("train"), tab("gardenia_train_capture"), strict=True)))
            check(x[0] == m and record(m, r)["ptr"].size == len(count) + 1)
            alt = describe(x, dict(q, value=np.zeros_like(q["value"])))
            check(np.array_equal(f.x[:, :cut], alt.x[:, :cut]) and not np.array_equal(f.x, alt.x))
        xs.append(f.x)
        ys.append(y)
        points.append(w)
        counts.append(count)
        details.append(
            dict(
                book=m["book"],
                n=len(count),
                measured=len(y),
                yes=int(y.sum()),
                active=int(w.sum()),
                marked=sum(bool(x) for x in truth),
                fields=cut,
                total=len(names),
            )
        )
        print(j + 1, m["book"], len(y), int(w.sum()), cut, len(names), flush=True)
    return (
        Features(np.vstack(xs), names, cut),
        np.concatenate(ys),
        np.concatenate(points),
        np.concatenate(counts),
        details,
    )


def main():
    start = clock()
    f, y, w, counts, inventory = collect()
    finish = clock()
    active = np.add.reduceat(w, np.r_[0, np.cumsum(counts[:-1])]) > 0
    mask = np.repeat(active, counts)
    rows = []
    models = {}
    for mode in MODES:
        x, names = f.choose(mode)
        for head in HEADS:
            if head == "rank":
                e = Examples(x[mask], names, w[mask], counts[active]).audit()
            else:
                e = Examples(x, names, y if head == "cdf" else w).audit()
            model, stat = train(e, "rank" if head == "rank" else "middle", steps=120)
            models[mode + "_" + head] = dict(names=names, data=model.model_to_string())
            rows.append(dict(mode=mode, head=head, **stat))
            print(mode, head, stat["loss"], stat["seconds"], flush=True)
            del e, model
    tmp = FIT.with_suffix(".stage")
    tmp.write_text(json.dumps(models, allow_nan=False))
    tmp.replace(FIT)
    check(json.loads(FIT.read_bytes()).keys() == models.keys())
    write("gardenia_learning", inventory)
    write("gardenia_trees", rows)
    write(
        "gardenia_fit",
        [
            dict(
                sha=digest(FIT),
                bytes=FIT.stat().st_size,
                setup=finish - start,
                seconds=clock() - start,
                requests=len(counts),
                available=int(active.sum()),
                measured=len(y),
            )
        ],
    )
    print("verified", len(rows), int(active.sum()), len(y))


if __name__ == "__main__":
    main()
