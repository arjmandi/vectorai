"""Reopen references only for these fixed decisions. Keep text and addresses local."""

import csv
import hashlib
import sys
from collections import defaultdict

import numpy as np
import orjson
import zstandard as zstd

from src.article_record import Record
from src.data import CACHE, RESULTS, key
from src.overview import BUDGETS, tokens
from src.paper_trace import (
    FIL,
    LABELS,
    LEVELS,
    LIMITS,
    METHODS,
    PANEL,
    PROMPTS,
    SIZE,
    check_panel,
    check_picks,
    emit,
    need,
    phrases,
    save,
    stamp,
)
from src.triangle_effect import compare
from src.velocity_store import check_seals

from .edit_build import available
from .ladder_audit import triples
from .ladder_data import NEW, ROOT
from .ladder_generate import COUNTS, REQUESTS
from .ladder_views import sheets
from .scidata import load
from .triangle_cases import early, read
from .triangle_grade import item_ids, papers, table


def old(stem):
    score = {}
    with (RESULTS / f"{stem}.csv").open() as f:
        for x in csv.DictReader(f):
            if x["method"] in ("edit_selected", "edit_direct"):
                k = x["id"], x["method"]
                need(k not in score)
                score[k] = x
    return score


def check_inputs():
    actual = table("ladder_generate_cases")
    prompts = read(CACHE / "gen_ladder_inputs.json")
    need(len(actual) == len(prompts) == 96)
    count = 0
    for part, n in zip(NEW[:4], COUNTS, strict=True):
        for row in load(part)[:n]:
            r, p = actual[count], prompts[count]
            count += 1
            s = " ".join(row["sentences"])
            need(r["part"] == part and r["id"] == p["item"] == row["id"])
            need(p["kind"] == "full" and p["requests"] == REQUESTS)
            need(int(r["truncated"]) == 0 and int(r["tokens"]) <= 16384)
            need(len(s.split()) == int(r["words"]))
            need(p["prefix"].endswith("\n\nTitle: " + row["title"] + "\n\nText: " + s + "\n\n"))
    need(count == 96)


def requests():
    for c in early("ladder"):
        if c.role != "original":
            continue
        affected = any(e.affected for e in c.events)
        raw = read(CACHE / "triangle" / (c.name + ".json")) if affected else None
        name = item_ids("ladder")[c.row]
        for j, t in enumerate(compare(c, raw)):
            need(t.affected == t.rerun or not t.affected)
            yield c.study, c.task, name, c.role, j, t


def generate(a):
    check_inputs()
    pos = {k: i for i, k in enumerate(item_ids("ladder"))}
    need(len(pos) == 96)
    indices = {k: i for i, k in enumerate(a["item"])}
    gen = np.full((96, 2, 3, 2), np.nan)
    src = np.zeros((96, 2, 3), bool)
    for (study, method, j), e in papers(requests()):
        key0 = pos[e.item], PROMPTS.index(method), j
        need(study == "ladder" and np.isnan(gen[key0]).all())
        gen[key0] = [e.values[i]["rl"] for i in (0, 2)]
        src[key0] = e.trial.affected
    need(np.isfinite(gen).all() and src.sum() == 24)
    return dict(row=np.array([indices[stamp(k)] for k in pos]), generation=gen, affected=src)


def group(part, i, a):
    stem = "ladder_audit_" + part.removeprefix("ladder_")
    panel = old(stem)
    saved = orjson.loads(
        zstd.ZstdDecompressor().decompress((RESULTS / f"{stem}_ranges.json.zst").read_bytes())
    )
    archive = orjson.loads((ROOT / f"text-{part}.json").read_bytes())
    truth = orjson.loads((ROOT / f"held-{part}.json").read_bytes())
    need(len(panel) == 2 * len(archive) == 2 * SIZE[i])
    logs = defaultdict(list)
    guard = [defaultdict(int, original=0) for _ in METHODS]
    hh = hashlib.sha256()
    rows = zip(
        np.flatnonzero(a["part"] == i),
        sheets(part),
        available([part], True),
        load(part),
        truth,
        archive,
        saved,
        strict=True,
    )
    for idx, doc, r, row, test, earlier, addresses in rows:
        ident = doc.identifier
        need(ident == test["id"] == earlier["id"] == addresses["id"] == r.identifier == row["id"])
        need(doc.target is None and "targets" not in row and test["targets"] == earlier["targets"])
        need(
            stamp(ident) == a["item"][idx]
            and key(test["body"]) == a["record"][idx] == row["bodyhash"]
        )
        hh.update(orjson.dumps(test["targets"]))
        logs["source"].append(LABELS.index(test["source"]))
        audit = Record(row, test["body"], test["targets"])
        s = tokens(" ".join(row["sentences"]))
        logs["coverage"].append(list(phrases(s, audit.target)))
        row_data = defaultdict(list)
        text_ids = {}
        coords = {}
        for m, k in enumerate(METHODS):
            p = a["pick"][idx, m]
            path = triples(doc, r.unpack(p))
            result = audit.metrics(path)
            txt = [audit.view(j, q).text for j, q in enumerate(path)]
            rl = [result[level] for level in LEVELS]
            row_data["rl"].append(rl)
            row_data["words"].append([result[f"words_{j}"] for j in range(3)])
            row_data["address"].append([coords.setdefault(q, len(coords)) for q in path])
            row_data["textid"].append([text_ids.setdefault(t, len(text_ids)) for t in txt])
            g = guard[m]
            g["verified"] += 3
            for field in (
                "broken",
                "omitted",
                "lost_words",
                "empty",
                "negative",
                "extended_missing",
            ):
                g[field] += int(result[field])
            need(not any(result[field] for field in ("broken", "omitted", "lost_words", "empty")))
            need(result["unique"] == result["words_2"])
            if k in ("selected", "direct"):
                method = "edit_" + k
                need(txt == earlier["texts"][method])
                ref = panel.pop((ident, method))
                need(ref["source"] == test["source"] and int(ref["index"]) == r.i)
                need(orjson.loads(orjson.dumps(path)) == addresses["plans"][method])
                need(all(abs(v - float(ref[u])) < 2e-13 for u, v in result.items()))
                g["original"] += 3
        for k, entries in row_data.items():
            logs[k].append(entries)
    need(not panel)
    info = [
        dict(part=part, method=name, papers=len(saved), **stats, references=hh.hexdigest())
        for name, stats in zip(METHODS, guard, strict=True)
    ]
    return dict(logs), info


def run(act):
    need(act in ("export", "verify") and not sys.flags.optimize and BUDGETS == LIMITS)
    check_seals(
        "PAPER-TRACE-PLAN",
        "PAPER-TRACE-READ-CODE",
        "PAPER-TRACE-READ",
        "PAPER-TRACE-GRADE-CODE",
        "LADDER_GENERATION",
        "EDIT_EVALUATION",
        "TRIANGLE-SCORE-CODE",
        "TRIANGLE-REPLAY-ALL",
        "TRIANGLE-CODE",
        "TRIANGLE-SCORE",
    )
    if act == "verify":
        check_seals("PAPER-TRACE-GRADE")
    with np.load(FIL, allow_pickle=False) as doc:
        a = dict(doc)
    check_picks(a)
    out = {k: a[k] for k in ("methods", "part", "item", "record")}
    out.update(prompts=PROMPTS, labels=LABELS)
    panels = {}
    for i in range(5) if act == "export" else reversed(range(5)):
        panels[i] = group(NEW[i], i, a)
        print(act, NEW[i], len(panels[i][0]["rl"]), flush=True)
    for k in panels[0][0]:
        out[k] = np.concatenate([panels[i][0][k] for i in range(5)])
    out.update(generate(a))
    b = {k: np.asarray(t) for k, t in out.items()}
    check_panel(a, b)
    save(PANEL, b, act)
    emit("guards", [r for i in range(5) for r in panels[i][1]], act)
    print("verified source replies", b["rl"].size, "generator replies", b["affected"].size)


if __name__ == "__main__":
    run(*sys.argv[1:])
