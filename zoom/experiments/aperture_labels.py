"""Locate true spans only for fitting and evaluation. No reference in the writer or read path."""

import sys

import numpy as np
import orjson

from src.data import CACHE, squad


def write(names):
    root = CACHE / "aperture"
    if "adv" in names:
        import pyarrow.parquet as pq

        data = pq.read_table(CACHE / "adv.parquet", columns=["answers", "id"]).to_pylist()
        n = max(len(x["answers"]["answer_start"]) for x in data)
        d = squad("adv")
        bounds = np.full((len(d.ids), n, 2), -1, dtype="i")
        for i, r in enumerate(data):
            assert r["id"] == d.ids[i]
            for j, (a, t) in enumerate(
                zip(r["answers"]["answer_start"], r["answers"]["text"], strict=True)
            ):
                bounds[i, j] = [a, a + len(t)]
        np.savez(root / "adv_labels.npz", labels=d.labels, bounds=bounds)
        names = [z for z in names if z != "adv"]
    if not names:
        return
    for src in ["train", "dev"]:
        data = orjson.loads((CACHE / (src + ".json")).read_bytes())["data"]
        gold = {
            q["id"]: [(v["answer_start"], v["answer_start"] + len(v["text"])) for v in q["answers"]]
            for r in data
            for p in r["paragraphs"]
            for q in p["qas"]
        }
        for name in names:
            if (src == "dev") != (name == "test"):
                continue
            d = squad(name)
            n = max(len(gold[i]) for i in d.ids)
            bounds = np.full((len(d.ids), n, 2), -1, dtype="i")
            for j, id0 in enumerate(d.ids):
                row = gold[id0]
                bounds[j, : len(row)] = row
            np.savez(root / f"{name}_labels.npz", labels=d.labels, bounds=bounds)
            print(name, len(bounds), n, flush=True)


if __name__ == "__main__":
    write(sys.argv[1:])
