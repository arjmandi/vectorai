"""An isolated read of every paid development proposal. The grader sees both anchor locations."""

import json
from time import perf_counter as clock

import numpy as np
from polarity_grade import MODULES
from polarity_wire import marker
from public_worker import worker
from qa_report import draws, gain
from scope_pilot import DEST, KINDS, MODES, RATES
from scope_sources import VERSIONS, prepare
from surface_fit import ROOT, checked
from surface_grade import decoded

from common import save_csv, save_json, verify


def evidence(truth, prediction, info, dictionary):
    if len(truth) != len(prediction):
        raise ValueError("Position count changed")
    correct = truth == prediction
    result = dict(n=len(truth), correct=int(correct.sum()))
    for key in ("subject", "aux", "adv", "next"):
        result[key] = int(all(correct[a:b].all() for a, b in info["spans"][key]))
    result["relation"] = int(result["subject"] and result["aux"] and result["adv"])
    result["support"] = int(all(correct[a:b].all() for a, b in info["supports"]))
    a, b = dictionary[truth], dictionary[prediction]
    result.update(lost=int((a & ~b).sum()), added=int((b & ~a).sum()), negative=int(a.sum()))
    return result


def examples(doc, y, tok, info):
    return [
        dict(a=a, b=b, truth=decoded(tok, doc[a:b])[:45], predicted=decoded(tok, y[a:b])[:45])
        for a, b in info["supports"]
    ]


def contrast(rows, n, *, modes=MODES, kinds=KINDS, rates=RATES):
    table = []
    checks = []
    w = draws(np.arange(n), 198805)
    for cap in rates:
        for style in kinds:
            scores = {k: {} for k in ("correct", "relation", "support", "four")}
            for method in modes:
                senses = [
                    r
                    for r in rows
                    if r["cap"] == cap and r["kind"] == style and r["method"] == method
                ]
                assert [(r["i"], r["version"]) for r in senses] == [
                    (j, v) for j in range(n) for v in VERSIONS
                ]

                def vector(k, senses=senses):
                    return np.asarray([a[k] for a in senses]).reshape(n, 4)

                quad = vector("support").prod(1)
                scores["four"][method] = 100 * (w @ quad) / n
                for m in ("relation", "support", "correct"):
                    den = w @ vector("n").sum(1) if m == "correct" else 4 * n
                    scores[m][method] = 100 * (w @ vector(m).sum(1)) / den
                fields = (
                    "n",
                    "correct",
                    "subject",
                    "aux",
                    "adv",
                    "next",
                    "relation",
                    "support",
                    "lost",
                    "added",
                    "negative",
                )
                table.append(
                    dict(
                        cap=cap,
                        kind=style,
                        method=method,
                        records=len(senses),
                        quads=n,
                        four=int(quad.sum()),
                        **{k: int(vector(k).sum()) for k in fields},
                        read_s=float(vector("read_s").sum()),
                        peak=int(vector("peak").max()),
                    )
                )
            for k, metric in scores.items():
                checks.append(
                    dict(
                        cap=cap,
                        kind=style,
                        metric=k,
                        **gain(metric, "field", modes[:-1], 1, 4 * len(kinds) * len(rates)),
                    )
                )
    return table, checks


def main():
    start = clock()
    tok = checked()
    docs, spec = prepare(tok)
    bank = marker(tok)
    cases = json.loads((ROOT / "scope-dev-writes.json").read_text())["cases"]
    rows = []
    samples = []
    with worker(MODULES, "polarity_reader") as client:
        for cnt, rec in enumerate(cases, 1):
            i, version, cap = rec["i"], rec["version"], rec["cap"]
            info = spec["dev"][i]
            assert rec["target"] == info["uids"][version]
            raw = docs["dev"][i][version]
            folder = DEST / f"{i}-{version}-{cap}"
            for kind in KINDS:
                for mode in MODES:
                    path = folder / f"{kind}-{mode}"
                    buf = verify(path, rec["files"][kind][mode]).read_bytes()
                    assert len(buf) == cap
                    out = client.ask(buf, [])
                    ids = out["ids"]
                    grade = evidence(raw, ids, info, bank)
                    rows.append(
                        dict(
                            i=i,
                            version=version,
                            cap=cap,
                            kind=kind,
                            method=mode,
                            **grade,
                            conflicts=int(out["conflicts"]),
                            read_s=float(out["read_s"]),
                            peak=int(out["peak"]),
                        )
                    )
                    if (i == 0 and kind == "standard" and mode in ("field", "fast")) or not grade[
                        "support"
                    ]:
                        samples.append(
                            dict(
                                i=i,
                                version=version,
                                cap=cap,
                                kind=kind,
                                method=mode,
                                supports=examples(raw, ids, tok, info),
                            )
                        )
            print(cnt, len(cases), round(clock() - start, 1), flush=True)
    table, checks = contrast(rows, len(docs["dev"]))
    save_csv(ROOT / "scope-dev-stage.csv", rows)
    save_csv(ROOT / "scope-dev-summary.csv", table)
    save_csv(ROOT / "scope-dev-checks.csv", checks)
    save_json(ROOT / "scope-dev-examples.json", dict(samples=samples, elapsed_s=clock() - start))


if __name__ == "__main__":
    main()
