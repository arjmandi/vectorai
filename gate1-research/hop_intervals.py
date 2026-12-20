"""Source-only check. Never drop an unavailable official interval."""

import json
from collections import Counter

import numpy as np
from hop_extended import check_nested, enlarged
from hop_grade import prompts, support
from hop_split import SPLIT, take
from surface_fit import ROOT, checked

from common import save_json


def main():
    tok = checked()
    spec = json.loads(SPLIT.read_text())
    report = {}
    for split in ("dev", "held"):
        out = Counter()
        for src, doc, raw in take(tok, spec, split):
            packet = prompts(doc)
            ans = support(tok, raw, doc)
            pos = [a["exact"][0] if a["exact"] else (-1, -1) for a in ans]
            if len(packet) != len(ans) or len(ans) > 5:
                raise ValueError("Bad prompt count")
            rec = enlarged(tok, raw, raw, np.asarray(pos), ans)
            check_nested(rec)
            if rec["steps"] != rec["possible"] or rec["whole_chain"] != 1:
                raise ValueError("Grader error")
            out.update(
                records=1,
                n=len(raw),
                paragraphs=src["paragraphs"],
                questions=1,
                steps=src["steps"],
                possible=rec["possible"],
                possible_original=rec["original"],
                complete=rec["all_supports"],
                zoom=rec["step_224"],
                unavailable=src["steps"] - rec["possible"],
            )
        report[split] = dict(out)
        print(split, report[split], flush=True)
    save_json(ROOT / "hop-intervals.json", report)


if __name__ == "__main__":
    main()
