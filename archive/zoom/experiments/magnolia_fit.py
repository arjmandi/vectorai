"""Train only on the previously enrolled fitting books. No development exposures or grades."""

import json
from collections import defaultdict
from time import perf_counter as clock

import numpy as np

from src.azalea_model import KERNELS, base_features, teach
from src.guten_clauses import describe
from src.guten_clauses import inputs as geometry
from src.guten_estimate import TARGETS, Examples, candidates, train
from src.guten_features import feature_rows
from src.magnolia_model import interval_input, regional_input
from src.magnolia_words import METHODS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_fit import readings
from .common import write
from .guten_data import require
from .guten_enroll import stored, target_file
from .magnolia_inputs import STORE
from .magnolia_words import local
from .rooted_data import tab

FIT = STORE / "estimate.json"


def sources(split):
    check_seals(
        "MAGNOLIA-FIT",
        "MAGNOLIA-FIT-CODE",
        "MAGNOLIA-WORD-CODE",
        "MAGNOLIA-" + split.upper() + "-WORDS",
    )
    for j, (items, rec) in enumerate(
        zip(readings(split), tab("magnolia_" + split + "_words"), strict=True)
    ):
        require(rec["split"] == split and int(rec["held"]) == (j % 4 if split == "train" else -1))
        word, likelihood = local(items[0], rec)
        require(word.shape == items[3].shape and len(likelihood) == items[2]["keep"].size)
        yield (*items, word, likelihood)


def collect():
    check_seals("GUTEN-LEARNING")
    records = defaultdict(list)
    for i, (items, ref) in enumerate(zip(sources("train"), tab("guten_learning"), strict=True)):
        m, d, z, v, slot, questions, shelf, guard, word, likelihood = items
        require(
            m["book"] == ref["book"]
            and m["split"] == "train"
            and digest(target_file(m)) == ref["sha"]
        )
        y = stored(m)
        x = feature_rows(d)
        present, offset, _ = y.events(d, x.anchor)
        rows, cols = np.nonzero(present)
        actual = (offset + np.floor(x.anchor).astype("i")[:, :, None])[rows, cols]
        clauses = describe(*geometry(shelf), questions, d, rows, cols, "reply")
        standard = base_features(clauses, guard, questions, rows)
        for k in METHODS:
            regions = regional_input(z, d, v, slot, word, likelihood, k, x)
            data, seen, _ = candidates(regions, y, d)
            require(np.array_equal(present, seen))
            for tag in TARGETS:
                records[k, tag].append(data[tag])
            spans = interval_input(clauses, rows, cols, slot, z, v, word, k, standard)
            for tag in KERNELS:
                target = teach(spans, actual, tag)
                if tag != KERNELS[0]:
                    same = records[k, KERNELS[0]][-1]
                    require(np.array_equal(same.x, target.x))
                    target = Examples(same.x, target.names, target.y, target.counts)
                records[k, tag].append(target)
        print("prepared", i + 1, m["book"], len(rows), len(clauses.x), flush=True)
    return records


class Bundle:
    def __init__(self):
        import lightgbm as lgb

        data = json.loads(FIT.read_bytes())
        self.models = {}
        for k in METHODS:
            for tag in (*TARGETS, *KERNELS):
                r = data[k + "_" + tag]
                self.models[k, tag] = (tuple(r["names"]), lgb.Booster(model_str=r["data"]))

    def predict(self, k, tag, example):
        names, model = self.models[k, tag]
        x = example.x
        require(example.names == names and np.isfinite(x).all())
        v = model.predict(x.reshape(-1, len(names)), raw_score=True, num_threads=1)
        require(np.isfinite(v).all())
        return v.reshape(x.shape[:-1])


def main():
    start = clock()
    bank = collect()
    split = clock()
    info = []
    values = {}
    for k in METHODS:
        for t in (*TARGETS, *KERNELS):
            sample = Examples.join(bank.pop((k, t)))
            model, stat = train(sample, "extent" if t in KERNELS else t)
            info.append(dict(method=k, target=t, **stat))
            values[k + "_" + t] = dict(names=sample.names, data=model.model_to_string())
            print(
                "trained",
                k,
                t,
                stat["examples"],
                stat["inputs"],
                round(stat["loss"], 6),
                flush=True,
            )
            del sample
    require(not bank)
    FIT.write_text(json.dumps(values))
    Bundle()
    write("magnolia_models", info)
    write(
        "magnolia_fit",
        [
            dict(
                sha=digest(FIT),
                bytes=FIT.stat().st_size,
                preparation=split - start,
                total=clock() - start,
            )
        ],
    )
    print("verified", len(values), round(clock() - start, 1))


if __name__ == "__main__":
    main()
