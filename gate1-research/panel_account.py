"""Exact packet component and selector costs for fully reported panels."""

import argparse
import json
from collections import Counter

from surface_fit import ROOT

from common import save_csv, save_json


def plans(rows, methods, direct):
    records = []
    for name in (*methods, "selector"):
        totals = Counter()
        seconds = 0.0
        unique = 0.0
        for row in rows:
            mode = row["selected"] if name == "selector" else name
            arm = row["outcomes"][mode]
            rate = arm["write"]["rate"]
            totals["header"] += rate["header"]
            for field in ("regions", "body", "padding", "signs", "rounding", "raw"):
                totals[field] += rate.get(field, 0)
            totals["total"] += row["cap"]
            if name == "selector":
                stages = [row["outcomes"][m]["write"] for m in direct]
            else:
                stages = [arm["write"]]
            fit = sum(t.get("write_s", t["fit_s"]) for t in stages)
            pre = [t.get("pre_s", t.get("setup_s", 0)) for t in stages]
            seconds += fit
            unique += fit - sum(pre) + max(pre)
        assert (
            8 * sum(totals[k] for k in ("body", "regions", "padding", "header"))
            + totals["signs"]
            + totals["rounding"]
            == 8 * totals["total"]
        )
        records.append(dict(name=name, **dict(totals), write_s=seconds, reuse_setup_s=unique))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("test", "transfer", "held"))
    parser.add_argument("rate", type=int)
    args = parser.parse_args()
    k = args.panel
    qa = k != "held"
    stem = f"qa-{k}-{args.rate}" if qa else f"turn-held-{args.rate}"
    result = json.loads((ROOT / (stem + "-audit.json")).read_text())
    if qa:
        from qa_report import collect
        from qa_run import ALL, FAMILIES

        seq = collect(k, args.rate, False)
        methods = ALL
        direct = [m for m in FAMILIES if m != "field"]
    else:
        from turn_report import collect
        from turn_wire import METHODS
        from turn_write import MODES

        seq = collect(args.rate, False)
        methods = MODES
        direct = [m for m in METHODS if m not in ("field", "euler")]
    assert len(seq) == result["passages"]
    out = plans(seq, methods, direct)
    save_csv(ROOT / (stem + "-bytes.csv"), out)
    joint = {}
    for m in ("teacher", *methods, "selector"):
        counts = Counter(both=0, field=0, rival=0, neither=0)
        for t in seq:
            key = t["selected"] if m == "selector" else m
            arm = t["teacher"] if key == "teacher" else t["outcomes"][key]
            for f, r in zip(t["outcomes"]["field"]["trace"], arm["trace"], strict=True):
                assert f["qid"] == r["qid"]
                counts[
                    ("neither", "rival", "field", "both")[2 * f["verified"] + r["verified"]]
                ] += 1
        joint[m] = dict(counts)
    save_json(ROOT / (stem + "-cross.json"), joint)
    print(stem, len(seq), len(out), flush=True)


if __name__ == "__main__":
    main()
