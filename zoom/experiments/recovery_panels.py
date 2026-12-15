"""Fresh local policy checks only. The base reader may have seen this training release."""

import hashlib

import numpy as np
import orjson

from src.data import CACHE, Panel, key, squad

from .common import write

RANGES = {"part1": (288, 339), "part2": (339, 393), "part3": (393, 442)}
PREVIOUS = ("fit", "tune", "check", "spare", "extra", "stress", "test", "adv")


def normalize(q):
    return " ".join(q.casefold().split())


def workload(panel):
    order = sorted(range(len(panel.ids)), key=lambda i: key("live:" + panel.ids[i]))
    seen, active = set(), []
    for i in order:
        if panel.queries[i] not in seen:
            active.append(i)
            seen.add(panel.queries[i])
    return np.array(active)


def read():
    used = {normalize(q) for k in PREVIOUS for q in squad(k).queries}
    articles = sorted(
        orjson.loads((CACHE / "train.json").read_bytes())["data"], key=lambda x: key(x["title"])
    )
    if len(articles) != 442:
        raise ValueError("Check release")
    for name, (start, end) in RANGES.items():
        docs, titles, entries = [], [], []
        for ix, art in enumerate(articles[start:end]):
            for passage in art["paragraphs"]:
                loc = len(docs)
                docs.append(passage["context"])
                titles.append(art["title"])
                for item in passage["qas"]:
                    entries.append(
                        (
                            key("live:" + item["id"]),
                            item["id"],
                            item["question"].strip(),
                            loc,
                            ix,
                            [v["text"] for v in item["answers"]],
                        )
                    )
        ids, qs, labels, cluster, refs = [], [], [], [], []
        for _, id_, q, loc, ix, y in sorted(entries):
            clean = normalize(q)
            if clean in used:
                continue
            used.add(clean)
            qs.append(q)
            ids.append(id_)
            labels.append(loc)
            cluster.append(ix)
            refs.append(y)
        panel = Panel(docs, qs, ids, np.array(cluster), np.array(labels), refs, titles)
        assert np.array_equal(workload(panel), np.arange(len(ids)))
        if len(qs) < 10016 or len(set(ids)) != len(qs):
            raise ValueError("Insufficient independent requests")
        yield name, panel


def describe():
    rows = []
    seen = set()
    for name, p in read():
        j = workload(p)[:10000]
        used = {normalize(p.queries[i]) for i in j}
        assert len(used) == 10000 and not used & seen
        seen.update(used)
        start, end = RANGES[name]
        rows.append(
            dict(
                panel=name,
                start=start,
                end=end,
                articles=len(set(p.cluster)),
                docs=len(p.docs),
                fresh=len(p.ids),
                scored=len(j),
                ordered_ids=hashlib.sha256("\n".join(p.ids[i] for i in j).encode()).hexdigest(),
                documents=hashlib.sha256(orjson.dumps(p.docs)).hexdigest(),
            )
        )
        print(name, len(p.docs), len(j), len(used))
    write("recovery_panels", rows)


if __name__ == "__main__":
    describe()
