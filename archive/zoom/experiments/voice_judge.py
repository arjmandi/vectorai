"""Reopen the sealed forecasts and displays for the original independent metrics."""

import csv
import gzip
import sys
from hashlib import sha256

import numpy as np

from src.data import RESULTS
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .distinction_judge import evaluate
from .distinction_write import open_masks
from .emphasis_write import store_csv
from .reader_replay import records
from .story_data import load
from .voice_write import archive, menu, old_names, output


def main(split):
    import torch

    from .article_cosine import Independent

    torch.set_num_threads(1)
    check_seals(
        "VOICE-PLAN",
        "VOICE-MENU",
        "VOICE-BALANCE",
        "VOICE-WRITER",
        "VOICE-JUDGE",
        "DISTINCTION-JUDGE",
        "VOICE-" + split.upper() + "-POSITIONS",
    )
    prefix = "voice_" + split + "_"
    dest = RESULTS / (prefix + "grades.csv.gz")
    ensure(not dest.exists())
    opts = menu(split)
    model = Independent()
    rows = []
    logs = []
    with (
        archive(split) as (books, restore),
        np.load(output(split)) as f,
        gzip.open(RESULTS / (prefix + "contract.csv.gz"), "rt") as s,
    ):
        contract = csv.DictReader(s)
        ensure(set(books) == set(f.files))
        for t in records(prefix + "cost"):
            bid = t["book"]
            ed = load(split, bid)
            current = f[bid]
            ensure(
                t["source"] == books[bid]["source"]
                and t["sha"] == sha256(current.tobytes()).hexdigest()
            )
            views = open_masks(current, ed, opts, restore(bid, ed))
            ensure(tuple(views) == (*old_names(split), *opts))
            data, stats = evaluate(model, split, bid, ed, views, contract)
            rows.extend(data)
            logs.append(stats)
            print(split, bid, len(logs), stats["unique"], round(stats["total"], 3), flush=True)
        ensure(next(contract, None) is None and len(logs) == len(books))
    store_csv(dest, rows)
    write(prefix + "judge", logs)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"]))
    main(sys.argv[1])
