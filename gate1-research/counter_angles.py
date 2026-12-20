"""Cross the paid schedule and conditional map without changing a single measured bit.

Only the grader sees gold directions. Aggregate after verifying the registered
panel, keeping both written versions and every changed and unchanged position.
"""

import argparse
import json
import resource
from collections import Counter
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from counter_data import split
from counter_reader import compatible, flat, probability, tag
from counter_report import SIDES, collect
from counter_trial import names
from string_screen import small
from surface_fit import ROOT
from surface_grade import decoded

from common import digest, save_csv, save_json, verify

MODES = ("field", "prior")


def packet(row, folder, side, name):
    info = row["sides"][side]["outcomes"][name]
    data = verify(folder / side / name, info["sha256"]).read_bytes()
    mode, w = flat(data)
    if mode != name or len(w) != row["cap"] or tag(w, name, info["write"]["soft"]) != data:
        raise ValueError("Method tag mismatch")
    return w, info


def reading(base, public, p, name):
    post, calls = probability(base, p, public, name)
    ids = p["groups"][base["g"]]
    return ids[np.arange(len(ids)), post.argmax(1)], post, calls


def grading(tok, p, public, row, side, folder, doc):
    if row["sides"][side]["uid"] != doc.uid:
        raise ValueError("Source order mismatch")
    txt = doc.ids
    pos = np.array(row["positions"], int)
    records = []
    edits = []
    by_mode = {}
    for writer in MODES:
        wire, ref = packet(row, folder, side, writer)
        base = read(wire, p)
        by_mode[writer] = wire
        ok = compatible(p, base)
        groups = p["groups"][base["g"]]
        index = groups == txt[:, None]
        valid = np.logical_and(ok, index).any(axis=1)
        options = ok.sum(1)
        measured = np.count_nonzero(base["signs"], axis=1)
        for reader in MODES:
            guess, q, calls = reading(base, public, p, reader)
            if writer == reader:
                if (
                    int((txt == guess).sum()) != ref["initial_correct"]
                    or (guess[pos] == txt[pos]).astype(int).tolist() != ref["first_edits"]
                ):
                    raise ValueError("Failed to reproduce diagonal")
            common = dict(
                i=row["i"],
                side=side,
                writer=writer,
                reader=reader,
                profile=base["profile"],
                shift=base["shift"],
                soft=int(base["soft"]),
            )
            records.append(
                dict(
                    **common,
                    positions=len(txt),
                    edits=len(pos),
                    right=int((txt == guess).sum()),
                    calls=calls,
                    changed_correct=int((txt[pos] == guess[pos]).sum()),
                    edit_signs=int(measured[pos].sum()),
                    target_signs=int(measured[row["targets"]].sum()),
                    signs=int(measured.sum()),
                )
            )
            for j in pos:
                j = int(j)
                edits.append(
                    dict(
                        **common,
                        site=j,
                        required=decoded(tok, txt[j : j + 1]).strip(),
                        read=decoded(tok, guess[j : j + 1]).strip(),
                        target=int(j in row["targets"]),
                        signs=int(measured[j]),
                        available=int(index[j].any()),
                        compatible=int(valid[j]),
                        alternatives=int(options[j]),
                        posterior=float(q[j, index[j]].sum()),
                        winner=float(q[j].max()),
                        correct=int(txt[j] == guess[j]),
                    )
                )
    return records, edits, int(by_mode["field"] == by_mode["prior"])


def joined(edits):
    lookup = {(x["i"], x["site"], x["side"], x["writer"], x["reader"]): x for x in edits}
    if len(lookup) != len(edits):
        raise ValueError("Duplicate observation")
    pairs = sorted(set((x["i"], x["site"]) for x in edits))
    summary = []
    for a in MODES:
        for b in MODES:
            items = [[lookup[i, t, s, a, b] for s in SIDES] for i, t in pairs]

            def score(v):
                return all(z["correct"] for z in v)

            def diagnosis(v):
                if score(v):
                    return "correct"
                bad = [x for x in v if not x["correct"]]
                if any(not x["available"] for x in bad):
                    return "outside_region"
                if any(not x["compatible"] for x in bad):
                    return "contradicted"
                if any(x["alternatives"] == 1 for x in bad):
                    return "unique"
                return "ambiguous"

            summary.append(
                dict(
                    writer=a,
                    reader=b,
                    edits=len(items),
                    correct=sum(map(score, items)),
                    target_correct=sum(score(v) and v[0]["target"] for v in items),
                    signs=sum(x["signs"] for v in items for x in v),
                    errors=dict(Counter(diagnosis(v) for v in items if not score(v))),
                )
            )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(768, 896))
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    start = clock()
    scope = "dev" if args.dev else "held"
    stem = f"counter-{scope}-{args.cap}"
    path = ROOT / f"{stem}-audit.json"
    if not args.dev and json.loads(path.read_text())["packets"] != 1360:
        raise ValueError("Incomplete panel")
    torch.set_num_threads(1)
    rows = collect(args.cap, dev=args.dev)
    tok, p, public, *_ = small()
    docs = split(tok)[0][scope][: len(rows)]
    trials = []
    edits = []
    same = 0
    with torch.inference_mode():
        for j, (row, pair) in enumerate(zip(rows, docs, strict=True)):
            _, folder = names(scope, j, args.cap)
            for s, doc in zip(SIDES, pair, strict=True):
                rec, cur, k = grading(tok, p, public, row, s, folder, doc)
                trials.extend(rec)
                edits.extend(cur)
                same += k
            print(j + 1, len(rows), flush=True)
    save_csv(ROOT / f"{stem}-angle-rows.csv", trials)
    save_csv(ROOT / f"{stem}-angles.csv", edits)
    summary = joined(edits)
    for y in summary:
        r = [x for x in trials if x["writer"] == y["writer"] and x["reader"] == y["reader"]]
        y["correct_positions"] = sum(x["right"] for x in r)
        y["target_signs"] = sum(x["target_signs"] for x in r)
        assert y["signs"] == sum(x["edit_signs"] for x in r)
    save_json(
        ROOT / f"{stem}-angle-summary.json",
        dict(
            source=digest(path),
            summary=summary,
            equal_inputs=same,
            records=len(rows) * 2,
            seconds=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
