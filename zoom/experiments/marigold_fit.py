"""Source word and answer-law training on the original 24 fitting books."""

import gc
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, RESULTS, key
from src.guten import check
from src.marigold import CONDITIONS, training_counts, validate
from src.marigold_features import Source, features
from src.marigold_model import Model, forest, probability
from src.tulip import save
from src.velocity_store import check_seals

from .camellia_check import answer_data
from .common import tokens, write
from .guten_data import catalog
from .tulip_fit import sources

BASE = CACHE / "marigold"


def capture():
    refs = answer_data(catalog("train"))
    all_rows = []
    all_labels = []
    all_sizes = []
    reports = []
    identity = None
    for j, (d, s, _) in enumerate(sources("train")):
        m = d[0]
        check(m["split"] == "train")
        source = Source.make(d[6], tokens)
        curves = s.expose(2)
        actual = sorted(refs[int(m["book"])])
        cases = hits = words = f1 = 0
        for i, (query, (hashed, ref)) in enumerate(zip(d[5], actual, strict=True)):
            check(hashed == key(query))
            row = features(source, d, curves, i, tokens(query), i == 0)
            if identity is None:
                identity = row.names, row.cuts
            check(identity == (row.names, row.cuts))
            answer = tokens(ref)
            y, lens = training_counts(row.terms, row.ranks, row.query, answer)
            cases += len(y)
            hits += int(y.sum())
            words += len(answer)
            f1 += y.sum() / max(1.0, len(answer))
            all_rows.append(row.x)
            all_labels.append(y)
            all_sizes.append(np.tile(lens, (len(y), 1)))
        print(j + 1, m["book"], cases, hits, words, flush=True)
        reports.append(
            dict(
                book=m["book"],
                split=m["split"],
                questions=len(actual),
                events=cases,
                positive=hits,
                reference=words,
                fraction=f1 / len(actual),
            )
        )
    check(len(all_rows) == 720 and len(reports) == 24)
    return np.vstack(all_rows), np.concatenate(all_labels), np.vstack(all_sizes), identity, reports


def file(k):
    check(k in CONDITIONS)
    return BASE / (k + ".npz")


def train(action):
    check(action in ("export", "verify"))
    check_seals(
        "MARIGOLD-PLAN",
        "MARIGOLD-FIT-PLAN",
        "MARIGOLD-CORE",
        "MARIGOLD-FIT-CODE",
        "CAMELLIA-CODE",
        "TULIP-FIT-CODE",
        "TULIP-SIGNAL-CODE",
    )
    BASE.mkdir(exist_ok=True)
    time = clock()
    x, y, lengths, (names, cuts), counts = capture()
    gc.collect()
    seconds = clock() - time
    print("assembled", x.shape, y.sum(), cuts, round(seconds, 2), flush=True)
    summary = []
    keep = y.astype(bool)
    for k, j in zip(CONDITIONS, cuts, strict=True):
        t = clock()
        a = np.ascontiguousarray(x[:, :j], "f")
        model = probability(a, y)
        split = clock()
        hist = forest(a[keep], lengths[keep])
        stop = clock()
        f = file(k)
        if action == "verify":
            check(f.exists())
        sha = save(f, dict(classifier=model.model_to_string(), names=np.array(names[:j]), **hist))
        confirm = Model.open(f)
        check(
            np.array_equal(
                confirm.machine.predict(a[:1024], num_threads=1),
                model.predict(a[:1024], num_threads=1),
            )
        )
        record = dict(
            model=k,
            features=j,
            questions=len(counts) * 30,
            events=len(y),
            positive=int(y.sum()),
            trees=len(hist["root"]),
            leaves=len(hist["counts"]),
            maximum=int(lengths.max()),
            setup=seconds,
            occurrence=split - t,
            length=stop - split,
            bytes=f.stat().st_size,
            sha=sha,
        )
        print(k, j, f.stat().st_size, round(stop - t, 3), flush=True)
        summary.append(record)
        del model, hist, confirm, a
        gc.collect()
    for k, rows in (
        ("coverage", counts),
        ("fit", summary),
        ("error", [validate(n) for n in (48, 64, 96, 128, 256, 512)]),
    ):
        k = "marigold_" + k
        if action == "export":
            check(not (RESULTS / (k + ".csv")).exists())
            write(k, rows)
        else:
            import csv

            with (RESULTS / (k + ".csv")).open() as stream:
                for r, z in zip(rows, csv.DictReader(stream), strict=True):
                    check(
                        all(
                            str(v) == z[key]
                            for key, v in r.items()
                            if key not in ("setup", "occurrence", "length")
                        )
                    )
    print("verified", action, len(summary), round(clock() - time, 2))


if __name__ == "__main__":
    train(sys.argv[1])
