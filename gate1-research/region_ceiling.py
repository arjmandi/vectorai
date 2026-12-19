"""An exclusion test on prior development packets, never an input to a writer."""

import json
from collections import Counter

import numpy as np
from polarity_wire import header
from rate_signs import inputs
from relation_order import TAGS, expand
from relation_order_fit import loaded
from scope_sources import prepare
from surface_fit import CACHE, ROOT
from surface_grade import decoded

from common import save_json, verify


def unit(tok, truth, j):
    for width in range(1, len(truth) + 1):
        for a in range(max(0, j - width + 1), min(j + 1, len(truth) - width + 1)):
            b = a + width
            z = decoded(tok, truth[a:b])
            if "�" not in z:
                return dict(text=z[:24], range=[int(a), int(b)])
    raise ValueError("Noncanonical source")


def main():
    tok, p = inputs()
    p.update(loaded())
    docs, _ = prepare(tok)
    cases = json.loads((ROOT / "scope-dev-writes.json").read_text())["cases"]
    record = []
    orders = {}
    for case in cases:
        i, v, c = case["i"], case["version"], case["cap"]
        loc = CACHE / "scope-dev" / f"{i}-{v}-{c}" / "standard-field"
        f, body = header(verify(loc, case["files"]["standard"]["field"]).read_bytes())
        g = expand(body[: f[9]], f[5], p, TAGS[f[4]])
        truth = docs["dev"][i][v]
        outside = ~(p["groups"][g] == truth[:, None]).any(1)
        missing = np.flatnonzero(outside)
        if c == 448:
            orders[i, v] = g
        else:
            np.testing.assert_array_equal(g, orders[i, v])
        if not len(missing):
            continue

        def name(x):
            return decoded(tok, np.array([x]))[:20]

        rows = []
        for j in missing:
            unique = np.flatnonzero(((p["groups"] == truth[j]) & p["valid"]).any(1))
            rows.append(
                dict(
                    j=int(j),
                    word=name(truth[j]),
                    unit=unit(tok, truth, int(j)),
                    required=unique.tolist(),
                    recorded=int(g[j]),
                )
            )
        record.append(
            dict(
                i=i,
                version=v,
                cap=c,
                n=len(truth),
                outside=len(missing),
                rows=rows,
                words=dict(Counter(x["word"] for x in rows)),
                inverse_errors=case["inverse_errors"],
            )
        )
    save_json(
        ROOT / "region-ceiling.json",
        dict(records=len(cases), failures=record, policy="first choices only"),
    )
    print([(a["i"], a["version"], a["cap"], a["words"]) for a in record])


if __name__ == "__main__":
    main()
