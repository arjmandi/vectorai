"""Replay the zero-eligibility fallback and two stronger full-passage controls."""

import sys
from time import perf_counter as clock

import numpy as np

from src.freesia import MAX_NEW, message
from src.freesia_book import validate
from src.hyacinth_device import encode, naive, run
from src.lilac import ANSWERS, check, signature
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .lilac_inputs import HOME, requests
from .magnolia_inputs import tokenizer
from .rooted_data import tab


def file(part):
    return HOME / (part + "-base.npz")


def restore(part):
    check_seals("LILAC-" + part.upper() + "-BASE", "LILAC-READ-CODE")
    rows = requests(part)
    (r,) = tab("lilac_" + part + "_base")
    check(r["signature"] == signature(rows) and r["sha"] == digest(file(part)))
    with np.load(file(part)) as a:
        scores = a["logp"]
        answers = a["answers"]
    check(
        scores.shape == (len(rows), len(ANSWERS), 2)
        and np.isfinite(scores).all()
        and (scores <= 0).all()
    )
    validate(answers)
    check(answers.shape == (len(rows), MAX_NEW) and not any(t.eligible() for t in rows))
    return rows, scores, answers


def read(net, part, t):
    from .freesia_probe import native
    from .freesia_speed import run as complete

    rows = requests(part)
    check(not any(r.eligible() for r in rows))
    sig = signature(rows)
    start = clock()
    x = [encode(t, message(r.question, (r.passage,))) for r in rows]
    labels = tuple(encode(t, k) for k in ANSWERS)
    check(not any(2 in v for v in labels))
    prep = clock() - start
    print(part, len(rows), max(map(len, x)), round(prep, 3), flush=True)
    stats = []
    all_scores = []
    results = []
    spent = 0.0
    count = 0
    padding = 0
    for j in range(0, len(x), 320):
        xx = x[j : j + 320]
        values, bill = run(net, xx, [labels] * len(xx))
        stats.append(bill)
        all_scores.append(values)
        begin = clock()
        choices, charges = complete(net, xx, 48)
        spent += clock() - begin
        results.extend(choices)
        count += len(charges)
        padding += sum(b["padded"] for b in charges)
        print(part, j, len(results), round(bill["seconds"], 3), round(spent, 3), flush=True)
    score = np.concatenate(all_scores)
    reply = np.full((len(x), MAX_NEW), -1, dtype="i")
    for j, v in enumerate(results):
        reply[j, : len(v)] = v
    lengths, caps = validate(reply)
    norm = diff = changed = 0
    if part == "train":
        selected = np.linspace(0, len(x) - 1, 8).astype(int)
        independent = np.stack([naive(net, x[i], labels) for i in selected])
        norm = np.max(abs(independent - score[selected]))
        diff = (independent.argmax(1) != score[selected].argmax(1)).sum()
        original = native(net, [x[i] for i in selected])
        changed = sum(v != results[i] for v, i in zip(original, selected, strict=True))
        check(norm < 0.003)
    temp = file(part).with_suffix(".draft.npz")
    np.savez(temp, logp=score, answers=reply)
    temp.replace(file(part))
    row = dict(
        part=part,
        n=len(rows),
        applied=0,
        **{k: sum(r[k] for r in stats) for k in stats[0] if k != "options"},
        maximum=max(map(len, x)),
        options=len(labels),
        prep=prep,
        generation=spent,
        schedules=count,
        generation_padded=padding,
        generated=lengths.sum(),
        capped=caps.sum(),
        independent=8 if part == "train" else 0,
        error=norm,
        disagree=diff,
        changed=changed,
        signature=sig,
        sha=digest(file(part)),
    )
    write("lilac_" + part + "_base", [row])
    print("verified", part, len(rows), norm, diff, changed)


def main(part):
    from .freesia_probe import load

    check_seals(
        "LILAC-PLAN",
        "LILAC-INPUTS",
        "LILAC-INPUT-CODE",
        "LILAC-READ-CODE",
        "HYACINTH-CODE",
        "FREESIA-DEVICE",
        "FREESIA-PROBE-CODE",
        "MAGNOLIA-INPUT-CODE",
    )
    t = tokenizer()
    read(load(), part, t)


if __name__ == "__main__":
    main(sys.argv[1])
