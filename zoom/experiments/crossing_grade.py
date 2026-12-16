"""Grade the frozen transfer decisions. Restore every acquisition before reading labels."""

import sys
import unicodedata
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_panel import build
from src.crossing import ORDER, PANELS, report, summarise, verify
from src.data import CACHE, squad
from src.velocity_store import check_seals

from .common import score, write
from .crossing_service import digest, observe, restore
from .observation_log import archive
from .reader_replay import compare, load, records


def agreement_check(y, raw, d, source, table):
    full = [t for t in table if t["window"] == "full"]
    require(len(full) == 2 and [int(t["positive"]) for t in full] == [0, 1], "Missing baseline")
    matched = (raw[:, :, 0] == y["starts"]) & (raw[:, :, 1] == y["ends"])
    out = []
    for row in full:
        take = source == int(row["positive"])
        require(take.sum() == int(row["pairs"]) > 0, "Pair inventory")
        a = dict(
            agree=matched[take].mean(),
            peak=(raw[:, :, 2] - 0.5 * raw[:, :, 3])[take].mean(),
            gap=raw[:, :, 4][take].mean(),
            f1=d[:, :, 1][take].mean(),
            prior=d[:, :, 0][take].mean(),
        )
        for key in a:
            out.append(abs(a[key] - float(row[key])))
            require(out[-1] < (1e-12 if key == "agree" else 2e-5), "Different inventory " + key)
    return float(max(out))


def labels(y, raw, data, ids, ix, target):
    n = len(data.queries)
    require(
        np.array_equal(np.sort(ix), np.arange(n))
        and len(set(data.ids)) == n
        and ids.shape == (n, 8)
        and ids.min() >= 0
        and ids.max() < len(data.docs)
        and set(target) == {"grade", "source", "cluster"},
        "Input mismatch",
    )
    a = target["grade"]
    source = target["source"]
    group = target["cluster"]
    require(
        np.array_equal(source, data.labels[ix, None] == ids)
        and np.array_equal(group, np.unique(data.cluster[ix], return_inverse=True)[1])
        and a.shape == (n, 8, 5, 2)
        and a.dtype == np.float32,
        "Grade mismatch",
    )
    # Keep stored float32 grades after independently reproducing both at original precision.
    d = a[:, :, [0, 4], 1].astype(float)
    expected = np.empty((*d.shape, 2), float)
    blanks = 0
    for i, j in np.ndindex(ids.shape):
        page = data.docs[ids[i, j]]
        for k, (start, end) in enumerate(((y["starts"][i, j], y["ends"][i, j]), raw[i, j, :2])):
            p, q = int(start), int(end)
            require(0 <= p < q <= len(page), "Invalid span")
            excerpt = page[p:q]
            blanks += int(excerpt != excerpt.strip())
            expected[i, j, k] = score(excerpt, data.refs[ix[i]])
    require(
        np.array_equal(a[:, :, [0, 4], :], expected.astype(np.float32)), "Span and grade disagree"
    )
    return (
        d,
        source,
        group,
        dict(
            spans=d.size, whitespace=blanks, max_rounding=float(np.abs(expected[..., 1] - d).max())
        ),
    )


def inventory(data):
    q = {" ".join(unicodedata.normalize("NFKC", a).casefold().split()) for a in data.queries}
    para = {data.docs[k] for k in data.labels}
    title = {data.title[k] for k in data.labels}
    return dict(questions=q, source_passages=para, source_titles=title)


def replay():
    bank = load("crossing")
    n = verify(bank, records("crossing_summary"), records("crossing_actions"))
    for name, rows in report(bank).items():
        n += compare(records("crossing_" + name), rows)
    print(n, "public rows reproduced", flush=True)


def main():
    check_seals(
        "CROSSING-PLAN",
        "CROSSING-SERVICE-CODE",
        "CROSSING-SERVICE",
        "CROSSING-GRADE-CODE",
        "VALUE_DATA",
    )
    logs = records("crossing_actions")
    ops = [(t["panel"], restore(t["panel"], t, logs)) for t in records("crossing_service")]
    require(
        tuple(p for p, _ in ops) == tuple(PANELS) and len(logs) == len(ORDER) * len(PANELS),
        "Incomplete acquisitions",
    )
    sets = {}
    audit, scores = [], []
    entries = defaultdict(list)
    for panel, actions in ops:
        y, raw, ids, ix = observe(panel)
        data = squad(panel)
        target = CACHE / "checks" / f"{panel}-target.npz"
        with np.load(target, allow_pickle=False) as t:
            d, source, groups, record = labels(y, raw, data, ids, ix, t)
        err = agreement_check(y, raw, d, source, records("value_inputs_" + panel))
        sets[panel] = inventory(data)
        ledger = build(y, raw, d, source, groups)
        audit.append(
            dict(
                panel=panel,
                n=ledger.n,
                documents=len(data.docs),
                groups=len(set(groups)),
                minimum=int(np.bincount(groups).min()),
                missed=int((source.sum(1) == 0).sum()),
                hard=int(ledger.flags[:, 3].sum()),
                late=int(ledger.flags[:, 2].sum()),
                **record,
                max_difference=err,
                target_sha=digest(target),
            )
        )
        for key, act in actions.items():
            summary, rows = summarise(panel, key, ledger, act)
            scores.append(summary)
            entries[key].extend(rows)
        controls = [
            entries[f"{j}_{k}"] for k in (0, 8) for j in ("retrieval", "locator", "learned")
        ]
        for off in (0, 3):
            same = [
                [{k: v for k, v in row.items() if k != "method"} for row in q]
                for q in controls[off : off + 3]
            ]
            require(same[0] == same[1] == same[2], "Different shared endpoints")
        print(panel, "checked", record["spans"], "spans", flush=True)
        del ledger
    for a in audit:
        for key, values in sets[a["panel"]].items():
            a[key] = len(values)
            a["shared_" + key] = len(set.intersection(*(v[key] for v in sets.values())))
    write("crossing_audit", audit)
    bank = archive("crossing", entries)
    write("crossing_summary", scores)
    verify(bank, records("crossing_summary"), logs)
    for k, rows in report(bank).items():
        write("crossing_" + k, rows)
    replay()


if __name__ == "__main__":
    if sys.argv[1:] == ["replay"]:
        replay()
    elif len(sys.argv) == 1:
        main()
    else:
        raise ValueError("Use no argument to grade, or replay to verify publicly")
