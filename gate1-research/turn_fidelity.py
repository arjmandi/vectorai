"""Compare a refit and/or a restored study with the four development receipts."""

import argparse
import json
from pathlib import Path

from surface_fit import ROOT
from turn_trial import DEV, check

from common import digest, save_json


def examine(root):
    pin = root / "turn-lock.json"
    code = json.loads(pin.read_text())
    output = []
    for i, b in DEV:
        key = f"{i:03}-{b}"
        path = Path(f"turn-dev/{key}.json")
        prior = json.loads((ROOT / path).read_text())
        this = json.loads((root / path).read_text())
        check(this, root / "tmp" / "surface" / "turn-packets" / "dev" / key)
        assert this["uid"] == prior["uid"]
        for k, r in prior["outcomes"].items():
            curr = this["outcomes"][k]
            output.append(
                dict(
                    i=i,
                    rate=b,
                    method=k,
                    same_bytes=curr["sha256"] == r["sha256"],
                    same_sse=r["sse"] == curr["sse"],
                    same_answers=r["trace"] == curr["trace"],
                    same_top1=curr["top1"] == r["top1"],
                    sse_change=curr["sse"] - r["sse"],
                    verified_diff=curr["verified"] - r["verified"],
                )
            )
    initial = json.loads((ROOT / "turn-lock.json").read_text())
    change = [k for k in code["files"] if code["files"][k] != initial["files"][k]]
    return dict(
        lock=digest(pin),
        changed_files=change,
        packets=len(output),
        **{
            k: sum(r[k] for r in output)
            for k in ("same_bytes", "same_sse", "same_answers", "same_top1")
        },
        cases=output,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", type=Path)
    parser.add_argument("--restored", type=Path)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    for label, root in vars(args).items():
        if root is not None:
            result = examine(root)
            save_json(ROOT / f"turn-replay-{label}.json", result)
            print(label, {k: v for k, v in result.items() if k != "cases"}, flush=True)


if __name__ == "__main__":
    main()
