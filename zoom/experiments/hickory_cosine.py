"""Independent representation check. No fitting uses these embeddings."""

import csv
import time

import numpy as np
import orjson
import torch

from src.data import RESULTS
from src.velocity_store import check_seals

from .article_cosine import Independent
from .common import write
from .hickory_fit import digest
from .hickory_grade import EMBED, GRADE, compare, local
from .hickory_select import OLD_NAMES
from .ladder_views import LEVELS

COSINE = RESULTS / "hickory_cosine.npz"


def historical():
    older = {}
    for group in ("older", "remaining"):
        with (RESULTS / f"subview_cosine_{group}.csv").open() as f:
            for r in csv.DictReader(f):
                if r["method"] in OLD_NAMES:
                    key = (r["part"], r["id"], r["method"])
                    older[key] = np.asarray([float(r[k]) for k in LEVELS])
    if len(older) != 2139 * 4:
        raise ArithmeticError("Earlier encoder comparison incomplete")
    return older


def run():
    check_seals("HICKORY-GRADES", "HICKORY-COSINE-CODE", "HICKORY-GRADE-CODE")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    earlier = historical()
    with np.load(GRADE) as f:
        ids = f["id"].tolist()
        labels = f["part"].tolist()
        expected = f["text_hash"].tolist()
    encoder = Independent()
    observed = []
    audit = []
    begin = time.perf_counter()
    for part, signature in zip(dict.fromkeys(labels), expected, strict=True):
        if signature != digest(local(part)):
            raise ArithmeticError("Local texts changed")
        records = orjson.loads(local(part).read_bytes())
        for lo in range(0, len(records), 16):
            seen = {}
            targets = []
            batch = []
            papers = records[lo : lo + 16]
            for item in papers:
                y = [seen.setdefault(s, len(seen)) for s in item["targets"]]
                if set(item["texts"]) != set(EMBED) or len(y) != 3:
                    raise ValueError("Check levels and controls")
                x = [[seen.setdefault(s, len(seen)) for s in item["texts"][k]] for k in EMBED]
                targets.append(y)
                batch.append(x)
            embeddings, extra = encoder.embed(list(seen))
            scores = (
                embeddings[np.array(targets)][:, None, :, :] * embeddings[np.array(batch)]
            ).sum(-1)
            largest = 0.0
            for item, arr in zip(papers, scores, strict=True):
                key = part, item["id"]
                if key != (labels[len(observed)], ids[len(observed)]):
                    raise ValueError("Paper order changed")
                for name in OLD_NAMES:
                    drift = np.max(np.abs(arr[EMBED.index(name)] - earlier.pop((*key, name))))
                    largest = max(largest, float(drift))
                observed.append(arr)
            if largest > 1.0e-4 or not np.isfinite(scores).all():
                raise ArithmeticError("Independent encoder drift")
            audit.append(
                dict(
                    part=part,
                    begin=lo,
                    papers=len(papers),
                    strings=len(seen),
                    extra=extra,
                    drift=largest,
                    elapsed=time.perf_counter() - begin,
                )
            )
            if lo % 80 == 0:
                print(part, lo, len(observed), largest, round(audit[-1]["elapsed"], 3), flush=True)
    if len(observed) != 2139 or earlier:
        raise ValueError("Independent scores incomplete")
    values = dict(
        grade=digest(GRADE), id=ids, part=labels, methods=EMBED, values=np.array(observed)
    )
    if COSINE.exists():
        compare(COSINE, values)
    else:
        np.savez_compressed(COSINE, **values)
        write("hickory_embedding", audit)
    print("verified independent", len(observed), max(a["drift"] for a in audit), flush=True)


if __name__ == "__main__":
    run()
