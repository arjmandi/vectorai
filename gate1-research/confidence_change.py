"""Paired changes after a single change of continuous measurement strength, all dev data."""

import numpy as np
from confidence_report import KEYS, MODES, collect
from qa_report import draws, gain
from surface_fit import ROOT

from common import save_csv


def item(x, mode, objective):
    r = x["records"][mode]
    return r["outcomes"][str(r["selection"][objective])]


def main():
    before, after = collect(), collect("blend")
    assert [(x["uid"], x["group"], x["energy"], x["cap"]) for x in before] == [
        (x["uid"], x["group"], x["energy"], x["cap"]) for x in after
    ]
    w = draws([x["group"] for x in after], 895432)
    energy = w @ np.array([x["energy"] for x in after])
    counts = {}
    for name, panel in [("before", before), ("after", after)]:
        for mode in MODES:
            for loss in panel[0]["records"][mode]["selection"]:
                r = [item(x, mode, loss) for x in panel]

                def tot(k, seq=r):
                    return w @ np.array([t[k] for t in seq])

                scores = dict(
                    rrse=100 * np.sqrt(tot("sse") / energy), top1=100 * tot("top1") / tot("tokens")
                )
                for key in ("verified", "preserved", "raw_48", "raw_112", "raw_224"):
                    scores[key] = 100 * tot(key) / tot("nq")
                counts[f"{name}-{mode}-{loss}"] = scores
    report = []
    for key in KEYS:
        scores = {m: s[key] for m, s in counts.items()}
        for name, contenders in [
            ("old_field", ["before-field-original"]),
            ("old_or_new_direct", [m for m in scores if "-field-" not in m]),
            (
                "old_or_new_same_loss",
                [m for m in scores if "-field-" not in m and m.endswith("-original")],
            ),
        ]:
            c = gain(
                scores,
                "after-field-original",
                contenders,
                -1 if key == "rrse" else 1,
                3 * len(KEYS),
            )
            report.append(dict(metric=key, comparison=name, **c))
    save_csv(ROOT / "blend-change.csv", report)


if __name__ == "__main__":
    main()
