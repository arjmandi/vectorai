"""Audit candidate SearchQA links without grading a model or reading the answer fields."""

import hashlib
from collections import Counter

from actor_inventory import mentions, reader
from surface_fit import ROOT

from common import save_json


def main():
    seen = set()
    out = []
    names = Counter()
    for i, rec in enumerate(reader()):
        s = rec["context"]
        ident = hashlib.sha256(s.encode()).hexdigest()
        if ident in seen:
            continue
        seen.add(ident)
        items = list(mentions(s))
        for a in items:
            names[a["sender"]] += 1
            names[a["recipient"]] += 1
            for b in items:
                if a["recipient"] != b["sender"] or a["sender"] == b["recipient"]:
                    continue
                text = []
                for x in (a, b):
                    u, v = x["where"]
                    text.append(s[max(0, u - 32) : v + 30])
                print(i, *text, sep=" | ", flush=True)
                out.append(
                    dict(
                        i=i,
                        sha256=ident,
                        verbs=[a["verb"], b["verb"]],
                        shared_length=len(a["recipient"].split()),
                        intervals=[a["where"], b["where"]],
                    )
                )
    save_json(
        ROOT / "actor-link.json",
        dict(candidates=out, names=len(names), recurring=sum(1 for n in names.values() if n > 1)),
    )


if __name__ == "__main__":
    main()
