"""Independent browser-engine parity for original source offsets and word budgets. Node required."""

import json
import random
import subprocess

from src.catalog import Catalog

from .books import OUT, ROOT, WORKS, export, files


def cases(key):
    rng = random.Random(277)
    data = export(key)
    cat = Catalog.load(*files(key))
    vocab = sorted(k for k in cat.forms if cat.forms[k] not in cat.stop)
    queries = []
    prompts = (
        data["examples"]
        + ["___", "the", "123xyzz", "I am", ""]
        + [" ".join(rng.choices(vocab, k=rng.randint(1, 6))) for _ in range(50)]
    )
    for q in prompts:
        rank = cat.search(q)
        picks = []
        for row in rank[:3]:
            p = cat.plan(q, row["chapter"])
            plans = []
            for precise in (True, False):
                for b in sorted(
                    {
                        0,
                        1,
                        7,
                        21,
                        32,
                        39,
                        119,
                        p.total,
                        p.total + 10,
                        *rng.choices(range(p.total), k=7),
                    }
                ):
                    v = p.open(b, precise)
                    plans.append(
                        [b, precise, v["words"], v["start"], v["end"], v["credit"], v["upper"]]
                    )
            picks.append([p.chapter - 1, p.anchor, p.offset, p.costs, plans])
        queries.append(
            [
                q,
                [[r["chapter"] - 1, r["score"]] for r in rank],
                bool(rank and rank[0]["scale_certified"]),
                picks,
            ]
        )
    samples = []
    for j in range(len(cat.book.sections) + 1):
        for b in [0, 1, 39, 64, 256, 512, 1024, 10**6]:
            for parent, protect in (
                [(None, None), (1024, None), (512, 64)] if j else [(None, None), (None, 64)]
            ):
                v = cat.book.open(b, j, parent, protect=protect)
                samples.append(
                    [b, j - 1, parent, protect, v["words"], v["inherited"], v["sentences"]]
                )
    return dict(book=data, queries=queries, overviews=samples)


def run():
    data = list(map(cases, WORKS))
    p = subprocess.run(
        ["node", str(ROOT / "lab" / "check.cjs")],
        input=json.dumps(data).encode(),
        stdout=subprocess.PIPE,
        check=True,
    )
    stats = json.loads(p.stdout)
    stats["queries"] = sum(len(e["queries"]) for e in data)
    print(stats)
    (OUT / "reader_parity.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    run()
