"""Frozen sentence evaluator on three extractive readers and two corrected prompts."""

import hashlib
import sys
from itertools import islice

import numpy as np
import orjson
import torch

from src.article_record import Record
from src.data import key
from src.overview import BUDGETS, overlap, tokens
from src.paper_meaning import NAMES, REPEAT, SOURCE, TOL, compare, cross, panel
from src.paper_trace import FIL, LEVELS, PANEL, PROMPTS, check_panel, emit, need, save, stamp
from src.velocity_store import check_seals

from .article_cosine import Independent
from .edit_build import available
from .ladder_audit import triples
from .ladder_data import MAIN, ROOT
from .ladder_generate import COUNTS
from .ladder_views import sheets
from .paper_trace_grade import check_inputs, requests
from .scidata import load
from .triangle_grade import papers, table


def content():
    check_inputs()
    with np.load(FIL, allow_pickle=False) as inp, np.load(PANEL, allow_pickle=False) as scored:
        a, b = dict(inp), dict(scored)
    check_panel(a, b)
    slot = {}
    for (_, method, j), e in papers(requests()):
        k = e.item, method, j
        need(k not in slot)
        slot[k] = " ".join(e.trial.text[2].split()[: BUDGETS[j]])
    need(len(slot) == 576)
    old = {}
    for part in MAIN:
        for x in table(part.replace("ladder_", "ladder_cosine_")):
            if x["method"] in ("edit_selected", "edit_direct"):
                k = x["id"], x["method"]
                need(k not in old)
                old[k] = [float(x[j]) for j in LEVELS]
    body, indices, previous = [], [], []
    names, _, _ = panel()
    for part, n in zip(MAIN, COUNTS, strict=True):
        truth = orjson.loads((ROOT / f"held-{part}.json").read_bytes())
        items = zip(
            islice(sheets(part), n),
            islice(available([part], True), n),
            load(part)[:n],
            truth[:n],
            strict=True,
        )
        for doc, case, row, item in items:
            h = len(indices)
            i = b["row"][h]
            ident = row["id"]
            need(doc.identifier == case.identifier == item["id"] == ident)
            need(names[h] == stamp(ident) and key(item["body"]) == a["record"][i])
            audit = Record(row, item["body"], item["targets"])
            text = [item["targets"]]
            for m in range(3):
                path = triples(doc, case.unpack(a["pick"][i, m]))
                score = audit.metrics(path)
                need(score["lost_words"] == score["omitted"] == score["broken"] == 0)
                text.append([audit.view(j, q).text for j, q in enumerate(path)])
            for name in PROMPTS:
                text.append([slot.pop((ident, name, k)) for k in range(3)])
            lexical = np.asarray(
                [
                    [overlap(tokens(t), r)[2] for t, r in zip(v, audit.target, strict=True)]
                    for v in text[1:]
                ]
            )
            exp = np.concatenate((b["rl"][i, :3], b["generation"][h, :, :, 1]))
            need(np.max(abs(exp - lexical)) < 1e-12)
            indices.append(names[h])
            body.append(text)
            previous.append([old[ident, "edit_" + method] for method in NAMES[:2]])
    need(not slot and len(indices) == 96)
    return body, np.array(previous)


def run(action):
    need(action in ("export", "verify") and not sys.flags.optimize)
    check_seals(
        "PAPER-TRACE-READ",
        "PAPER-TRACE-GRADE",
        "PAPER-TRACE-GRADE-CODE",
        "PAPER-MEANING-PLAN",
        "PAPER-MEANING-CODE",
        "PAPER-MEANING-MODEL",
        "LADDER_COSINE",
    )
    if action == "verify":
        check_seals("PAPER-MEANING-BASE")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = Independent()
    data, old = content()
    names, cohort, _ = panel()
    total = np.empty((len(names), len(NAMES) + 1, 3, 384), dtype="f")
    visited = set()
    chunks = 0
    batch = 15 if action == "export" else 9
    for i in range(0, len(data), 12):
        start = i if action == "export" else len(data) - i - 12
        block = range(start, start + 12)
        plan = list(block) if action == "export" else list(reversed(block))
        keys = {}
        order = [
            [[keys.setdefault(t, len(keys)) for t in level] for level in data[j]] for j in plan
        ]
        vectors, pads = model.embed(list(keys), batch=batch)
        total[plan] = vectors[np.array(order)]
        visited.update(plan)
        chunks += pads
        print(action, start, len(keys), pads, flush=True)
    need(visited == set(range(96)))
    c = cross(total[:, 0], total[:, 1:])
    err = np.max(abs(old - compare(c, cohort)["cosine"][:, :2]))
    need(err < TOL, err)
    out = SOURCE if action == "export" else REPEAT
    save(out, dict(item=names, methods=NAMES, old=old, cos=c), "export")
    signature = hashlib.sha256(orjson.dumps(data)).hexdigest()
    emit(
        "meaning_" + action,
        [
            dict(
                cases=len(names),
                strings=total[:, :, :, 0].size,
                pairs=c.size,
                extra=chunks,
                batch=batch,
                old_drift=err,
                input=signature,
            )
        ],
        "export",
    )
    print("verified independent evaluation", signature, err)


if __name__ == "__main__":
    run(*sys.argv[1:])
