"""Independent implementation of the released code's strict partial-match test plus full ratios."""

import re
from collections import Counter

import numpy as np
from rapidfuzz import fuzz, utils

from src.data import RESULTS
from src.index import terms

from .common import write
from .relic_data import released


def metrics(answer, quote):
    if not answer or not answer.strip():
        return np.zeros(9)
    a, b = terms(quote), terms(answer)
    common = sum((Counter(a) & Counter(b)).values())
    v = fuzz.partial_ratio(quote, answer, processor=utils.default_process)
    z = fuzz.ratio(quote, answer, processor=utils.default_process)
    return np.array(
        [
            v > 90,
            z > 90,
            2 * common / max(1, len(a) + len(b)),
            len(answer.split()),
            len(answer) / len(quote),
            z / 100.0,
            v / 100.0,
            " ".join(a) in " ".join(b),
            " ".join(a) == " ".join(b),
        ],
        dtype=float,
    )


METRICS = [
    "partial",
    "full",
    "f1",
    "words",
    "length_ratio",
    "whole_similarity",
    "partial_similarity",
    "contains_text",
    "exact_text",
]


def run():
    df = released()
    avail = [
        re.sub("^response_", "", k)
        for k in df.columns
        if k.startswith("response_") and not k.endswith("ERROR")
    ]
    rows = []
    output = {}
    for m in avail:
        flags = {
            "all": np.ones(len(df), bool),
            "close": df.close_reading_example.to_numpy(),
            "human": df.human_eval_set.to_numpy(),
        }
        values = []
        ok = []
        for _, x in df.iterrows():
            ans = x["response_" + m]
            valid = isinstance(ans, str) and bool(ans) and x.isna()["response_" + m + "_ERROR"]
            ok.append(valid)
            values.append(metrics(ans if valid else "", x.answer_quote_text))
        values = np.array(values)
        output[m] = values
        for tag, group in flags.items():
            if m == "human" and tag != "human":
                continue
            val = group & np.array(ok)
            row = dict(
                model=m,
                group=tag,
                n=int(group.sum()),
                valid=int(val.sum()),
                **dict(zip(METRICS, values[group].mean(0), strict=True)),
                valid_ratio=float(values[val, 4].mean()) if val.any() else np.nan,
            )
            rows.append(row)
            if tag == "all":
                print(
                    m,
                    round(row["partial"], 4),
                    round(row["full"], 4),
                    round(row["f1"], 4),
                    round(row["valid_ratio"], 3),
                    flush=True,
                )
    write("relic_responses", rows)
    np.savez_compressed(RESULTS / "relic_responses.npz", metrics=METRICS, **output)


if __name__ == "__main__":
    run()
