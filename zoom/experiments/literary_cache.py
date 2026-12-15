"""Re-encode the text in a CPU reference interpreter. No labels enter this script."""

import csv
import json
import sys
import time

import numpy as np
import torch

from .literary_bert import CACHE, RESULTS, Encoder, document, prompts


def run(net, name):
    with open(RESULTS / "relic_inventory.csv") as f:
        inv = list(csv.DictReader(f))
    if name == "adapt":
        older = [x for x in inv if x["tag"] == "train"]
        fresh = [x for x in inv if x["tag"] == "extra"][10000:]
        assert len(older) == 12288 and len(fresh) == 14576
        keep = older + fresh
        banned = {x["book"] for x in inv if x["tag"] in ("val", "test")}
        assert not {x["book"] for x in keep}.intersection(banned)
    else:
        keep = [x for x in inv if x["tag"] == name]
    books = json.loads((CACHE / "relic_sources.json").read_bytes())
    queries = json.loads((CACHE / "relic_queries.json").read_bytes())
    times = []
    home = CACHE / "novel_encoding"
    home.mkdir(exist_ok=True)
    for title in sorted({x["book"] for x in keep}, key=lambda x: len(books[x])):
        dest = home / f"{name}_{title}.npz"
        idx = np.array([int(x["row"]) for x in keep if x["book"] == title])
        if not dest.exists():
            t0 = time.perf_counter()
            doc = books[title]
            start = document(len(doc))
            px = [" ".join(doc[i : i + 5]) for i in start]
            embeddings, dl = net.embed(px, 224)
            t1 = time.perf_counter()
            texts = [x for i in idx for x in prompts(queries[i])]
            query, ql = net.embed(texts, 384)
            query = query.reshape(len(idx), 5, 384)
            t2 = time.perf_counter()
            assert np.isfinite(query).all() and np.isfinite(embeddings).all()
            tmp = dest.with_suffix(".partial.npz")
            np.savez(
                tmp,
                query=query.astype("f2"),
                doc=embeddings.astype("f2"),
                rows=idx,
                start=start,
                dl=dl,
                ql=ql,
                seconds=[t1 - t0, t2 - t1],
            )
            tmp.replace(dest)
        with np.load(dest) as f:
            assert np.array_equal(f["rows"], idx)
            d, q = f["seconds"]
            times.append(
                dict(
                    split=name,
                    book=title,
                    requests=len(idx),
                    windows=len(f["dl"]),
                    doc_tokens=f["dl"].sum(),
                    query_tokens=f["ql"].sum(),
                    write_s=d,
                    encode_s=q,
                    doc_bytes=768 * len(f["dl"]),
                    query_bytes=768 * len(f["ql"]),
                )
            )
        print(
            name,
            title,
            len(idx),
            len(books[title]),
            round(d, 2),
            round(q, 2),
            round(sum(z["write_s"] + z["encode_s"] for z in times), 1),
            flush=True,
        )
        with open(RESULTS / f"literary_encode_{name}.csv", "w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=times[0].keys())
            out.writeheader()
            out.writerows(times)


if __name__ == "__main__":
    torch.set_num_threads(3)
    model = Encoder()
    for name in sys.argv[1:]:
        assert name in ("adapt", "test", "val")
        run(model, name)
