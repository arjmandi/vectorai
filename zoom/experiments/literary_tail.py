"""Independent lexical forecasts on requests outside the training and service sets."""

import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.data import CACHE, OUT, RESULTS
from src.literary import Novel

from .common import write
from .relic_data import books, questions


def panel():
    df = pd.read_csv(RESULTS / "relic_inventory.csv")
    v = df[df.tag == "extra"].iloc[10000:]
    assert len(v) == 14576
    return v.row.to_numpy(), v.book.to_numpy()


def main():
    rows, group = panel()
    query = questions()
    novels = books()
    heads = [
        CatBoostClassifier().load_model(str(OUT / f"letters-{name}.cbm"))
        for name in ("cover", "center")
    ]
    records = []
    home = CACHE / "novel_encoding"
    for book in sorted(set(group), key=lambda title: len(novels[title])):
        dst = home / f"tail_{book}.npz"
        selected = rows[group == book]
        if not dst.exists():
            t0 = time.perf_counter()
            library = Novel(novels[book])
            t1 = time.perf_counter()
            step = max(2, min(22, 180000 // library.n))
            ids = []
            logits = []
            for lo in range(0, len(selected), step):
                subset = selected[lo : lo + step]
                z = library.inputs([(query[i]["before"], query[i]["after"]) for i in subset])
                ids.append(z.ids)
                logits.append(
                    np.stack(
                        [
                            m.predict(
                                z.x.reshape(-1, z.x.shape[-1]),
                                thread_count=1,
                                prediction_type="RawFormulaVal",
                            ).reshape(z.ids.shape)
                            for m in heads
                        ],
                        axis=2,
                    )
                )
            temp = dst.with_suffix(".temporary.npz")
            np.savez(
                temp,
                rows=selected,
                ids=np.concatenate(ids),
                logits=np.concatenate(logits).astype("f"),
                seconds=[t1 - t0, time.perf_counter() - t1],
            )
            temp.replace(dst)
            del library
        with np.load(dst) as data:
            assert np.array_equal(data["rows"], selected)
            setup, read = data["seconds"]
        records.append(dict(book=book, requests=len(selected), write_s=setup, read_s=read))
        print(book, len(selected), round(setup + read, 2), flush=True)
        write("literary_tail", records)


if __name__ == "__main__":
    main()
