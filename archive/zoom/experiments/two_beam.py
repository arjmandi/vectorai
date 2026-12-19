"""Where do the original Beam Retrieval development predictions actually align?"""

import zlib
from collections import Counter

import numpy as np
import orjson
import pandas as pd

from src.two_reader import Panel, finish
from src.two_scoring import grades, surface
from src.twowiki import HOME, rows, separated

from .common import write
from .fetch import download, sha
from .two_load import load
from .two_titles import december

SOURCE = "https://raw.githubusercontent.com/canghongjian/beam_retriever/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/2wiki_pred_best.json"
DIGEST = "006b14ffadea9400aa433e9ebdf139b5056b3dcff31eaa6157d7d2dcbee8b05a"


def read_external():
    path = download(SOURCE, HOME / "beam.json")
    if sha(path) != DIGEST:
        raise ValueError("Check upstream positions")
    return orjson.loads(path.read_bytes())


def sets(a, b):
    return int(a == b), 2 * len(a & b) / (len(a) + len(b))


def position_check(mapping):
    report = []
    for version, stream in [("apr", rows), ("dec", december)]:
        n = matched = valid = count = indices = names = 0
        fi, ft = [], []
        ids = set()
        for row in stream("dev"):
            n += 1
            qid = row["_id"]
            if qid in ids:
                raise ValueError("Duplicate question id")
            ids.add(qid)
            if qid not in mapping:
                continue
            matched += 1
            got = set(mapping[qid])
            if not got or min(got) < 0 or max(got) >= len(row["context"]):
                continue
            valid += 1
            truth = {t for t, _ in row["supporting_facts"]}
            count += int(len(got) == len(truth))
            gold = {i for i, (t, _) in enumerate(row["context"]) if t in truth}
            chosen = {row["context"][i][0] for i in got}
            x, y = sets(got, gold)
            indices += x
            fi.append(y)
            x, y = sets(chosen, truth)
            names += x
            ft.append(y)
        report.append(
            dict(
                version=version,
                n=n,
                external=len(mapping),
                matched=matched,
                valid=valid,
                count=count,
                index_ok=indices,
                index_f1=np.mean(fi),
                titles_ok=names,
                titles_f1=np.mean(ft),
            )
        )
    write("twowiki_alignment", report)
    print(report, flush=True)
    april, old = report
    if not (
        old["matched"] == old["valid"] == old["n"] == old["external"]
        and old["index_ok"] / old["valid"] > 0.99
        and april["index_ok"] / april["valid"] < 0.1
    ):
        raise ValueError("Do not compare unaligned positions")


def compare(mapping):
    records = orjson.loads(zlib.decompress((HOME / "answers-dec.zlib").read_bytes()))
    model, _ = load("dec", complete=True)
    inputs, divergent, detail, comparisons = [], [], [], []
    for n, (row, entry) in enumerate(zip(december("dev"), records, strict=True)):
        q, truth = separated(row)
        if entry["q"] != q.qid:
            raise ValueError("Question drift")
        titles = [t for t, _ in row["context"]]
        key = {t for t, _ in truth}
        original = {i for i, t in enumerate(titles) if t in key}
        loc = set(mapping[row["_id"]])
        beam = {titles[i] for i in loc}
        saved = entry["selected"]
        found = set(saved["learned"])
        got = {i for i, t in enumerate(titles) if t in found}
        paired = dict(
            id=n,
            beam_title=int(beam == key),
            local_title=int(found == key),
            beam_index=int(loc == original),
            local_index=int(got == original),
            same=int(beam == found),
            size=len(key),
            local_size=len(found),
        )
        answer = frozenset(map(tuple, entry["support"]))
        target = surface(q)
        stats = grades(target, answer, truth)
        paired.update(local_em=stats["em"], local_f1=stats["f1"])
        if beam != found:
            panel = Panel(q, tuple(target), tuple(target.values()))
            panel.nominate([i for i, t in enumerate(panel.names) if t in beam])
            inputs.append(panel)
            divergent.append((n, truth))
        else:
            paired.update(exchange_em=stats["em"], exchange_f1=stats["f1"])
        detail.append(paired)
        for tag, chosen in {"beam": beam, **{k: set(x) for k, x in saved.items()}}.items():
            if tag == "beam":
                ids = loc
            else:
                ids = {j for j, t in enumerate(titles) if t in chosen}
            comparisons.append(
                dict(
                    method=tag,
                    title=sets(chosen, key)[0],
                    title_f1=sets(chosen, key)[1],
                    index=sets(ids, original)[0],
                    index_f1=sets(ids, original)[1],
                    count=int(len(chosen) == len(key)),
                )
            )
    # Exploratory swap. It changes only the titles supplied to the downstream model.
    reviewed = model.review(inputs, [p.run("full", 0) for p in inputs])
    for p, out, (i, truth) in zip(inputs, reviewed, divergent, strict=True):
        stats = grades(surface(p.row), finish(p, out), truth)
        detail[i].update(exchange_em=stats["em"], exchange_f1=stats["f1"])
    frame = pd.DataFrame(detail)
    write("twowiki_beam_pairs", frame.to_dict("records"))
    summary = pd.DataFrame(comparisons).groupby("method").mean().reset_index()
    write("twowiki_beam", summary.to_dict("records"))
    print(summary.round(6).to_string(index=False))
    print("counts", Counter(zip(frame.beam_title, frame.local_title, strict=True)))
    print("swap", len(inputs), frame[["local_em", "exchange_em", "local_f1", "exchange_f1"]].mean())


if __name__ == "__main__":
    data = read_external()
    position_check(data)
    compare(data)
