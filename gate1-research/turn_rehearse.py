"""Dry run the reporter on recorded development receipts only."""

import json

from surface_fit import ROOT
from turn_report import aggregate
from turn_trial import DEV, check, names

from common import save_json


def main():
    rows = []
    for i, b in DEV:
        path, folder = names("dev", i, b)
        evidence = json.loads(path.read_text())
        check(evidence, folder)
        stats, cost, comp, summary = aggregate([evidence])
        assert all(t["score"] == t["score"] for t in comp)
        note = dict(
            i=i,
            rate=b,
            cap=evidence["cap"],
            questions=evidence["questions"],
            packets=summary["packets"],
            method=stats,
        )
        rows.append(note)
        print(
            i,
            b,
            evidence["cap"],
            stats[1]["rrse"],
            stats[1]["verified"],
            summary["packets"],
            flush=True,
        )
    save_json(ROOT / "turn-rehearsal.json", rows)


if __name__ == "__main__":
    main()
