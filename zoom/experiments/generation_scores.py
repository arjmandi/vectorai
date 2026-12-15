"""Score greedy continuations after removing all previous answers from the prompt cache."""

import re
import sys
import time

import numpy as np
import orjson

from src.data import CACHE, RESULTS, squad
from src.overview import BUDGETS, overlap, render, tokens

from .common import bootstrap, score, write
from .scidata import load


def summary():
    d = load("reserve")[:24]
    records = orjson.loads((CACHE / "gen_summary_outputs.json").read_bytes())
    assert len(records) == len(d) * 2
    paths = orjson.loads((RESULTS / "joint_reserve_paths.json").read_bytes())
    compiled = {
        name: [r["path"] for r in paths if r["method"] == name]
        for name in [
            "joint",
            "increment",
            "cap_rewrite",
            "individual",
            "lead",
            "lexrank",
            "fit_mmr",
        ]
    }
    rows = []
    times = []

    def add(i, name, outputs):
        for j, s in enumerate(outputs):
            n = len(s.split())
            pred = " ".join(s.split()[: BUDGETS[j]])
            a, b, c = overlap(tokens(pred), tokens(d[i]["targets"][j]))
            rows.append(
                dict(
                    index=i,
                    id=d[i]["id"],
                    method=name,
                    level=j,
                    words=len(pred.split()),
                    exceeded=int(n > BUDGETS[j]),
                    r1=a,
                    r2=b,
                    rl=c,
                )
            )

    for t in records:
        i = t["item"]
        name = "qwen_" + t["kind"]
        add(i, name, [v["text"] for v in t["answers"]])
        for j, v in enumerate(t["answers"]):
            times.append(
                dict(
                    index=i,
                    method=name,
                    level=j,
                    shared=t["shared"],
                    source_plus_request=v["total_tokens"],
                    evaluated=v["input"],
                    generated=v["generated"],
                    ttft=v["first_token_s"],
                    seconds=v["seconds"],
                    peak_gb=v["peak_gb"],
                )
            )
    for name, p in compiled.items():
        for i, doc in enumerate(d):
            add(i, name, render(doc["sentences"], p[i]))
    write("generation_summary_detail", rows)
    write("generation_summary_time", times)
    methods = list(dict.fromkeys(r["method"] for r in rows))

    def matrix(name):
        return np.array(
            [
                [r[k] for k in ["words", "exceeded", "r1", "r2", "rl"]]
                for r in rows
                if r["method"] == name
            ]
        ).reshape(-1, 3, 5)

    results = []
    for name in methods:
        v = matrix(name)
        a, lower_ci, u = bootstrap(
            (matrix("joint")[:, :, 4] - v[:, :, 4]).mean(1), np.arange(len(v))
        )
        results.append(
            dict(
                method=name,
                n=len(v),
                macro=v[:, :, 4].mean(),
                exceeded=v[:, :, 1].sum(),
                **{
                    f"{s}_{j}": v[:, j, k].mean()
                    for k, s in [(0, "words"), (2, "r1"), (3, "r2"), (4, "rl")]
                    for j in range(3)
                },
                delta=a,
                lo=lower_ci,
                hi=u,
            )
        )
    write("generation_summary", results)
    for r in results:
        print(r["method"], round(r["macro"] * 100, 3), r["exceeded"])


def parse(s):
    first = s.splitlines()[0] if s else ""
    match = re.match(r"^\s*\[\s*(\d+)\s*\]\s*[:\-]?\s*(.*)$", first)
    if not match:
        return -1, s
    return int(match.group(1)) - 1, match.group(2).strip().strip('"“”')


def qa():
    from src.library import Reader, serialize
    from src.net import Net
    from src.read import SpanReader

    d = squad("test")
    groups = orjson.loads((CACHE / "gen_qa_map.json").read_bytes())
    records = orjson.loads((CACHE / "gen_qa_outputs.json").read_bytes())
    assert len(records) == len(groups)
    enc = Net("bge")
    span = SpanReader()
    span([("Which word?", "Here is one word.")])
    enc.embed(["warm model"], query=True)
    time_rows = []
    scores = []

    def measure(name, g, j, pid, answer, source, work):
        if 0 <= pid < len(source):
            text = d.docs[source[pid]]
        else:
            text = ""
        hit = 0 <= pid < len(source) and d.labels[j] == source[pid]
        exact = bool(answer) and answer in text
        em, f1 = score(answer, d.refs[j])
        scores.append(
            dict(
                method=name,
                group=g,
                id=d.ids[j],
                reads=work,
                valid_id=int(bool(text)),
                verbatim=int(exact),
                em=em,
                f1=f1,
                located=int(hit),
                grounded=f1 * hit,
            )
        )

    for context, res in zip(groups, records, strict=True):
        g = context["group"]
        assert g == res["item"]
        ids = context["selected"]
        pids = context["docs"]
        for _k, (j, v) in enumerate(zip(ids, res["answers"], strict=True)):
            pid, answer = parse(v["text"])
            measure("qwen", g, j, pid, answer, pids, 0)
        t = res["answers"]
        time_rows.append(
            dict(
                method="qwen",
                group=g,
                n=len(ids),
                shared_tokens=res["shared"],
                build_s=t[0]["first_token_s"],
                total_s=res["seconds"],
                later_mean_ms=1000 * np.mean([v["seconds"] for v in t[1:]]),
                cold_last_s=res["cold"]["seconds"],
                same_last=int(t[-1]["text"] == res["cold"]["text"]),
            )
        )
        path = CACHE / f"gen-{g}.vzm"
        t0 = time.perf_counter()
        serialize([d.docs[p] for p in pids], enc, path)
        reader = Reader(path, enc, span)
        build = time.perf_counter() - t0
        for tag in ["fixed1", "two-1.7", "protect", "fixed8"]:
            ts = []
            for j in ids:
                tick = time.perf_counter()
                v = reader.read([d.queries[j]], method=tag)[0]
                ts.append(time.perf_counter() - tick)
                measure(tag, g, j, v.passage, v.answer, pids, v.reads)
            time_rows.append(
                dict(
                    method=tag,
                    group=g,
                    n=len(ids),
                    shared_tokens="",
                    build_s=build,
                    total_s=build + sum(ts),
                    later_mean_ms=1000 * np.mean(ts[1:]),
                    cold_last_s="",
                    same_last="",
                )
            )
        print("group", g, "complete", flush=True)
    write("generation_qa_detail", scores)
    write("generation_qa_time", time_rows)
    rows = []
    for name in dict.fromkeys(r["method"] for r in scores):
        entries = [r for r in scores if r["method"] == name]
        rows.append(
            dict(
                method=name,
                n=len(entries),
                **{
                    u: np.mean([r[u] for r in entries])
                    for u in ["reads", "valid_id", "verbatim", "em", "f1", "located", "grounded"]
                },
                total_s=sum(r["total_s"] for r in time_rows if r["method"] == name),
            )
        )
    write("generation_qa", rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "summary":
            summary()
        elif s == "qa":
            qa()
        else:
            raise ValueError(s)
