"""Train both controls on the same book split, without opening development grades."""

import json
from collections import defaultdict
from time import perf_counter as clock

import numpy as np

from src.azalea_model import KERNELS, MODES, align, base_features, regional, span_features, teach
from src.azalea_scope import Guard
from src.azalea_words import FOLDS
from src.guten import Shelf
from src.guten_clauses import describe
from src.guten_clauses import inputs as geometry
from src.guten_estimate import TARGETS, Examples, candidates, train
from src.guten_features import feature_rows
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_inputs import HOME, read
from .azalea_words import load
from .common import write
from .guten_capture import load as capture
from .guten_data import catalog, inputs, require
from .guten_enroll import stored, target_file
from .rooted_data import tab

FIT = HOME / "model.json"


def readings(split):
    check_seals(
        "AZALEA-" + split.upper() + "-WORDS",
        "AZALEA-" + split.upper() + "-CAPTURE",
        "GUTEN-OBSERVATIONS",
        "GUTEN-FEATURES",
        "GUTEN-CLAUSES",
        "AZALEA-CORE",
        "AZALEA-FIT",
        "AZALEA-FIT-CODE",
    )
    for j, (m, c, r) in enumerate(
        zip(
            catalog(split),
            tab("azalea_" + split + "_capture"),
            tab("azalea_" + split + "_words"),
            strict=True,
        )
    ):
        stamp, d = capture(m)
        require(
            c["source"] == stamp["book"]["sha"]
            and c["sha"] == r["source"]
            and int(r["hold"]) == (j % FOLDS if split == "train" else -1)
        )
        meta, z = read(m, c)
        del z["values"]
        v = load(m, r)
        book = inputs(m)
        shelf = Shelf.build(book.chunks)
        slot = align(z, d, v)
        guard = Guard.from_shelf(shelf)
        yield m, d, z, v, slot, book.questions, shelf, guard


def collect():
    check_seals("GUTEN-LEARNING")
    records = defaultdict(list)
    for i, ((m, d, z, v, slot, questions, shelf, guard), record) in enumerate(
        zip(readings("train"), tab("guten_learning"), strict=True)
    ):
        require(
            m["book"] == record["book"]
            and m["split"] == "train"
            and digest(target_file(m)) == record["sha"]
        )
        y = stored(m)
        x = feature_rows(d)
        active, offset, _ = y.events(d, x.anchor)
        rows, cols = np.nonzero(active)
        actual = (offset + np.floor(x.anchor).astype("i")[:, :, None])[rows, cols]
        clauses = describe(*geometry(shelf), questions, d, rows, cols, "reply")
        base = base_features(clauses, guard, questions, rows)
        for k in MODES:
            regions = regional(z, d, v, slot, k, x)
            data, seen, _ = candidates(regions, y, d)
            require(np.array_equal(active, seen))
            for tag in TARGETS:
                records[k, tag].append(data[tag])
            spans = span_features(clauses, rows, cols, slot, z, v, k, base)
            for tag in KERNELS:
                target = teach(spans, actual, tag)
                if tag != KERNELS[0]:
                    same = records[k, KERNELS[0]][-1]
                    require(np.array_equal(same.x, target.x))
                    target = Examples(same.x, target.names, target.y, target.counts)
                records[k, tag].append(target)
        print("fit-data", m["book"], i + 1, len(rows), len(clauses.x), flush=True)
    return records


class Bundle:
    def __init__(self):
        import lightgbm as lgb

        content = json.loads(FIT.read_bytes())
        self.entries = {}
        for k in MODES:
            for tag in (*TARGETS, *KERNELS):
                item = content[k + "_" + tag]
                self.entries[k, tag] = (tuple(item["names"]), lgb.Booster(model_str=item["data"]))

    def predict(self, k, tag, example):
        names, model = self.entries[k, tag]
        x = example.x
        require(example.names == names and np.isfinite(x).all())
        result = model.predict(x.reshape(-1, len(names)), raw_score=True, num_threads=1)
        require(np.isfinite(result).all())
        return result.reshape(x.shape[:-1])


def main():
    start = clock()
    records = collect()
    finish = clock()
    summary = []
    encoded = {}
    for k in MODES:
        for tag in (*TARGETS, *KERNELS):
            sample = Examples.join(records.pop((k, tag)))
            model, stat = train(sample, "extent" if tag in KERNELS else tag)
            summary.append(dict(method=k, target=tag, **stat))
            encoded[k + "_" + tag] = dict(names=sample.names, data=model.model_to_string())
            print(
                "trained",
                k,
                tag,
                stat["examples"],
                stat["inputs"],
                round(stat["loss"], 5),
                flush=True,
            )
            del sample
    require(not records)
    FIT.write_text(json.dumps(encoded))
    Bundle()
    write("azalea_models", summary)
    write(
        "azalea_fit",
        [
            dict(
                sha=digest(FIT),
                bytes=FIT.stat().st_size,
                preparation=finish - start,
                total=clock() - start,
            )
        ],
    )
    print("verified", len(encoded), round(clock() - start, 3))


if __name__ == "__main__":
    main()
