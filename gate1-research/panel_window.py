"""Audit only the ten raw one-word changes that moved the textbook answer."""

import json
import resource
from time import perf_counter as clock

from panel_year import answers
from qa_data import ROOT, checked_model, cohorts
from qa_encode import qa_model
from qa_head import Reader, best, starts

from common import digest, save_json


def measure(logits, n, j, question_size):
    windows = starts(n)
    rows = []
    for k, s in enumerate(windows):
        a, b = logits[len(windows) * j + k]
        left = question_size
        right = left + min(n - s, 320)
        x, y, value = best(a[left:right], b[left:right])
        null = float(a[0] + b[0])
        rows.append(
            dict(
                start=s,
                stop=s + right - left,
                span=[x + s, y + s],
                raw=value,
                null=null,
                score=value - null,
            )
        )
    return rows


def collect(reader, doc, prompts, ids, j):
    logits = []

    def record(module, args, out):
        a = out.start_logits.detach().numpy()
        b = out.end_logits.detach().numpy()
        logits.extend(zip(a, b, strict=True))

    handle = reader.model.register_forward_hook(record)
    try:
        traces = answers(reader, doc, prompts, ids)
    finally:
        handle.remove()
    if len(logits) != len(starts(len(ids))) * len(prompts):
        raise ValueError("Missing window scores")
    offset = len(reader.tok.encode(prompts[j], add_special_tokens=False).ids[:189]) + 2
    table = measure(logits, len(ids), j, offset)
    top = max(table, key=lambda w: w["score"])
    if top["span"] != traces[j]["range"]:
        raise ValueError("Window score audit disagreed with model")
    return table, traces[j]


def comparison(old, new, location, legal):
    if len(old) != len(new):
        raise ValueError("Different numbers of windows")
    good = max((r for r in old if r["span"] in legal), key=lambda u: u["score"])
    best = max(new, key=lambda u: u["score"])
    diff = []
    for a, b in zip(old, new, strict=True):
        if (a["start"], a["stop"]) != (b["start"], b["stop"]):
            raise ValueError("Window boundaries changed")
        if not a["start"] <= location < a["stop"] and a != b:
            raise ValueError("Unaffected window changed")
        if a["start"] == best["start"]:
            diff.append(
                dict(
                    same=a["span"] == b["span"],
                    start=a["start"],
                    before=a["span"],
                    after=b["span"],
                    raw_gain=b["raw"] - a["raw"],
                    null_gain=a["null"] - b["null"],
                    initial_margin=a["score"] - good["score"],
                    final_margin=b["score"] - good["score"],
                )
            )
    if good not in new or len(diff) != 1:
        raise ValueError("Winning gold window not preserved")
    return diff[0]


def main():
    source = ROOT / "qa-test-1280-swap.json"
    t = clock()
    data = json.loads(source.read_text())
    tok = checked_model()
    doc = cohorts(tok, True)["test"][data["i"]]
    j = data["j"]
    if doc.question_rows[j]["qid"] != data["qid"]:
        raise ValueError("Wrong question")
    prompts = [q["question"] for q in doc.question_rows]
    reader = Reader(qa_model(), None, tok)
    old, trace = collect(reader, doc, prompts, doc.ids, j)
    if trace != data["baseline"]["raw"]["test"]:
        raise ValueError("Changed baseline")
    out = []
    for x in data["rows"]:
        if not x["delta"]:
            continue
        if x["arm"] != "raw" or x["shares_window"]:
            raise ValueError("Unexpected intervention")
        ids = doc.ids.copy()
        k = x["position"]
        if tok.id_to_token(int(ids[k])) != x["was"]:
            raise ValueError("Wrong source piece")
        ids[k] = tok.token_to_id(x["now"])
        new, trace = collect(reader, doc, prompts, ids, j)
        if trace["range"] != x["range"] or trace["verified"] != x["verified"]:
            raise ValueError("Changed read")
        out.append(
            dict(
                i=k,
                was=x["was"],
                now=x["now"],
                windows=new,
                **comparison(old, new, k, data["spans"]),
            )
        )
        print(k, x["was"], x["now"], round(clock() - t, 1), flush=True)
    save_json(
        ROOT / "qa-test-1280-windows.json",
        dict(
            source=digest(source),
            baseline=old,
            probes=out,
            elapsed=clock() - t,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
