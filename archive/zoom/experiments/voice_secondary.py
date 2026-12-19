"""Follow-up for the validation-selected direct writer after the primary missed."""

import json
import sys

import numpy as np

from src.beacon_stats import draws
from src.data import OUT
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .distinction_report import intervals
from .reader_replay import compare, records


def table():
    check_seals("VOICE-CHOICE", "VOICE-TEST-REPORT", "VOICE-VAL-REPORT")
    choice = json.loads((OUT / "voice-choice.json").read_bytes())
    main = choice["control"]
    rows = []
    for sp, n in (("val", 19), ("test", 15)):
        data = records("voice_" + sp + "_books")
        by = {(x["method"], x["book"], int(x["slot"])): x for x in data}
        book = list(dict.fromkeys(x["book"] for x in data))
        names = list(dict.fromkeys(x["method"] for x in data))
        ensure(len(book) == n and len(by) == len(data) == len(names) * n * 3)
        bootstrap = draws([n], n=10000, seed=919381) / n
        for other in names:
            if other == main:
                continue
            for metric in ("top", "rougeL", "lexical", "cosine", "words", "runs"):
                delta = np.array(
                    [
                        [
                            float(by[main, b, s][metric]) - float(by[other, b, s][metric])
                            for s in range(3)
                        ]
                        for b in book
                    ]
                )
                width = delta.mean(0)
                data4 = np.column_stack([delta.mean(1), delta])
                vals = bootstrap @ data4
                for j, slot in enumerate((-1, 0, 1, 2)):
                    x = data4[:, j]
                    win = int(np.sum(x > 1e-12))
                    lose = int(np.sum(x < -1e-12))
                    leave = (x.sum() - x) / (n - 1)
                    rows.append(
                        dict(
                            split=sp,
                            books=n,
                            method=main,
                            other=other,
                            measure=metric,
                            slot=slot,
                            **intervals(vals[:, j]),
                            wins=win,
                            ties=n - win - lose,
                            losses=lose,
                            minimum=width.min(),
                            omit_low=leave.min(),
                            omit_high=leave.max(),
                        )
                    )
    return rows


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["export"]))
    result = table()
    key = "voice_secondary"
    if sys.argv[1:]:
        write(key, result)
    print(key, compare(records(key), result))
