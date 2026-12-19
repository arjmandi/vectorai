"""Early versus late attention on two known errors. Inputs fixed before comparing the paths."""

import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from margin_report import shared
from polarity_wire import marker, read
from schedule_law import distribution
from scope_pilot import DEST
from scope_sources import prepare
from surface_fit import ROOT, checked

from common import save_json, verify


def grade(model, pkt, p, raw, tok, target):
    group = p["groups"][pkt["g"]]
    tabs = []
    for profile in ("full", "flat", "rise", "fall"):
        for mode, steps in (
            ("field", 8),
            ("field", 32),
            ("frozen", 24),
            ("one", 1),
            ("phase", 8),
            ("time", 16),
        ):
            start = clock()
            q, info = distribution(pkt, p, model, profile, mode, steps)
            dt = clock() - start
            ids = group[np.arange(len(q)), q.argmax(1)]
            a = int(raw[target])
            y = int(ids[target])
            tabs.append(
                (
                    q,
                    ids,
                    dict(
                        profile=profile,
                        mode=mode,
                        n=steps,
                        **info,
                        elapsed_s=dt,
                        correct=int(np.sum(ids == raw)),
                        token=tok.decode([y]),
                        confidence=float(q[target, group[target] == a].sum()),
                    ),
                )
            )

    def pick(key, mode, n):
        return next(
            (a, b) for a, b, r in tabs if (r["profile"], r["mode"], r["n"]) == (key, mode, n)
        )

    def compare(left, right):
        x, y = left
        a, b = right
        delta = np.linalg.norm(x - a) / np.linalg.norm(a)
        return dict(
            relative=float(delta),
            sup=float(np.abs(x - a).max()),
            changes=int((y != b).sum()),
            fixed=int(((y != raw) & (b == raw)).sum()),
            spoiled=int(((y == raw) & (b != raw)).sum()),
        )

    errors = {
        r: compare(pick(r, "field", 8), pick(r, "field", 32))
        for r in ("full", "flat", "rise", "fall")
    }
    reversal = {
        mode: compare(pick("rise", mode, n), pick("fall", mode, n))
        for mode, n in (("field", 32), ("frozen", 24), ("one", 1), ("phase", 8), ("time", 16))
    }
    changes = []
    a, b = [pick(r, "field", 32) for r in ("rise", "fall")]
    for j in np.flatnonzero(a[1] != b[1]):

        def name(x, j=j):
            return tok.decode([int(x[j])])

        changes.append(
            dict(
                j=int(j),
                truth=name(raw),
                rise=name(a[1]),
                fall=name(b[1]),
                separation=float(np.abs(a[0][j] - b[0][j]).max()),
            )
        )
    return dict(
        target=target,
        truth=tok.decode([int(raw[target])]),
        n=len(raw),
        rows=[v for _, _, v in tabs],
        accuracy=errors,
        reversal=reversal,
        changes=changes,
    )


def main():
    begin = clock()
    torch.set_num_threads(1)
    tok = checked()
    bank = marker(tok)
    docs, meta = prepare(tok)
    p, model = shared()
    previous = json.loads((ROOT / "scope-dev-writes.json").read_text())["cases"]
    rows = []
    for i, version in [(0, "original"), (1, "markers")]:
        record = next(r for r in previous if (r["i"], r["version"], r["cap"]) == (i, version, 448))
        sha = record["files"]["standard"]["field"]
        blob = verify(DEST / f"{i}-{version}-448" / "standard-field", sha).read_bytes()
        pkt, _ = read(blob, p, bank)
        raw = docs["dev"][i][version]
        target = meta["dev"][i]["spans"]["adv"][0][0]
        observation = grade(model, pkt, p, raw, tok, target)
        rows.append(dict(i=i, version=version, cap=len(blob), digest=sha, **observation))
        print(i, version, observation["reversal"], observation["changes"], flush=True)
    save_json(
        ROOT / "schedule-pilot.json",
        dict(
            cases=rows,
            elapsed_s=clock() - begin,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
