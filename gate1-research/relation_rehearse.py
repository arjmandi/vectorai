"""Dry run the reporter on both development cases. One document gives no uncertainty interval."""

import json

from relation_report import aggregate
from relation_trial import checked, names
from surface_fit import ROOT

from common import save_csv, save_json


def review():
    spec = json.loads((ROOT / "relation-blocks.json").read_text())
    summaries = []
    times = []
    summary = {}
    for i, cap in [(0, 2048), (1, 1792)]:
        path, folder = names("dev", i, cap)
        source = spec["dev"]["rows"][i]
        entry = checked(path, source, "dev", i, cap, "development", folder)
        table, cost, _, audit = aggregate([entry], cap)
        summary[str(cap)] = {k: v for k, v in audit.items() if k not in ("draws", "passed", "seed")}
        summaries.extend([dict(i=i, cap=cap, **r) for r in table])
        times.extend([dict(i=i, cap=cap, **r) for r in cost])
        print(
            i,
            cap,
            len(entry["outcomes"]),
            entry["questions"],
            audit["discordance"]["counts"],
            flush=True,
        )
    save_csv(ROOT / "relation-examples.csv", summaries)
    save_csv(ROOT / "relation-examples-costs.csv", times)
    save_json(ROOT / "relation-rehearsal.json", summary)


if __name__ == "__main__":
    review()
