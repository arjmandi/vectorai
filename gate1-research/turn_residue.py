"""Keep every remaining exception at the highest registered DROP rate."""

import argparse
from collections import Counter

from surface_fit import ROOT
from turn_report import collect

from common import save_json


def examine(rows, method):
    events = []
    c = Counter()
    for r in rows:
        mode = r["selected"] if method == "selector" else method
        x = r["outcomes"][mode]
        t = r["teacher"]
        wrong = r["n"] - x["top1"]
        initial = r["n"] - x["initial_correct"]
        c.update(
            sources=1,
            questions=r["questions"],
            exact_state=int(x["sse"] == 0),
            exact_pieces=int(wrong == 0),
            wrong=wrong,
            initial=initial,
            zero_error_wrong=int(wrong > 0 and x["sse"] == 0),
            full_read_failures=sum(1 - q["verified"] for q in t["trace"]) if x["sse"] == 0 else 0,
            perfect_surface_failures=sum(1 - q["verified"] for q in x["trace"])
            if wrong == 0
            else 0,
            soft=int(x["write"]["soft"]),
        )
        if wrong or initial or x["sse"] > 0:
            changes = Counter()
            for a, b in zip(t["trace"], x["trace"], strict=True):
                if a["qid"] != b["qid"] or a["verified"] != b["verified"]:
                    raise ValueError("Answer change needs separate check")
                for i, w in enumerate((48, 112, 224)):
                    changes[str(w)] += a["levels"][i] - b["levels"][i]
            events.append(
                dict(
                    i=r["i"],
                    cap=r["cap"],
                    mode=mode,
                    n=r["n"],
                    sse=x["sse"],
                    initial=initial,
                    wrong=wrong,
                    examples=x["examples"],
                    reference=t["examples"],
                    soft=x["write"]["soft"],
                    literal_losses=dict(changes),
                    record=x["sha256"],
                )
            )
    return dict(counts=dict(c), events=events)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    rows = collect(16, check_packets=not args.archived)
    results = {m: examine(rows, m) for m in ("field", "row", "selector")}
    save_json(ROOT / "turn-held-16-residue.json", results)
    print([x["counts"] for x in results.values()])


if __name__ == "__main__":
    main()
