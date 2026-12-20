"""What actually varies at the exact rate? Audit original bytes and all saved decisions."""

import argparse
import hashlib
import json
from collections import Counter

from counter_reader import METHODS, flat
from counter_trial import SIDES, names
from surface_fit import ROOT

from common import save_csv, save_json, verify


def audit(rows, cap):
    totals = {k: Counter() for k in METHODS}
    table = []
    for row in rows:
        i = row["i"]
        for side in SIDES:
            source = row["sides"][side]
            ref = source["outcomes"]["prior"]
            records = {}
            for name in METHODS:
                r = source["outcomes"][name]
                w = r["write"]
                buf = verify(names("held", i, cap)[1] / side / name, r["sha256"]).read_bytes()
                mode, base = flat(buf)
                if mode != name or len(base) != cap:
                    raise ValueError("Wrong method or size")
                if base[32:] != buf[32:]:
                    raise ValueError("Body changed")
                records[name] = base
                zero = [int(c["sse"] == 0 and c["mismatch"] == 0) for c in w["choices"]]
                if w["loss"] == 0 and w["index"] != zero.index(1):
                    raise ValueError("Tie order mismatch")
                same_plan = base == records["prior"]
                same_lift = w["soft"] == ref["write"]["soft"]
                same_body = base[32:] == records["prior"][32:]
                first = r["initial_correct"]
                row_counts = dict(
                    records=1,
                    same_plan=int(same_plan),
                    same_body=int(same_body),
                    same_lift=int(same_lift),
                    soft=int(w["soft"]),
                    exact_wording=int(r["top1"] == row["n"]),
                    exact_state=int(r["sse"] == 0),
                    same_trace=int(r["trace"] == ref["trace"]),
                    teacher_trace=int(r["trace"] == source["teacher"]["trace"]),
                    first=first,
                    n=row["n"],
                    exact_first=int(first == row["n"]),
                    all_four=int(sum(zero[::2]) == 4),
                )
                totals[name].update(row_counts)
                table.append(
                    dict(
                        i=i,
                        side=side,
                        name=name,
                        chosen=w["index"],
                        zeros="".join(map(str, zero)),
                        raw=r["sha256"],
                        canonical=hashlib.sha256(base).hexdigest(),
                        **row_counts,
                    )
                )
    return table, totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(768, 896))
    cap = parser.parse_args().cap
    key = f"counter-held-{cap}"
    stats = json.loads((ROOT / (key + "-audit.json")).read_text())
    if stats["pairs"] != 34 or stats["packets"] != 1360:
        raise ValueError("Incomplete panel")
    rows = [json.loads(names("held", i, cap)[0].read_text()) for i in range(34)]
    if not all(row["cap"] == cap and row["i"] == i for i, row in enumerate(rows)):
        raise ValueError("Missing version")
    table, totals = audit(rows, cap)
    save_csv(ROOT / (key + "-identity.csv"), table)
    save_json(ROOT / (key + "-identity.json"), totals)
    print("verified", len(table), dict(totals["field"]))


if __name__ == "__main__":
    main()
