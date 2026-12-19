"""Replay all header tags on the same seven development pairs before the contextual lift."""

import json
from collections import Counter
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from counter_data import split
from counter_packets import filename
from counter_reader import METHODS, compatible, flat, probability, tag
from margin_report import shared
from qa_report import draws, gain
from surface_fit import ROOT, checked
from surface_grade import decoded

from common import save_csv, save_json, verify


def main():
    start = clock()
    torch.set_num_threads(1)
    p, public = shared()
    tok = checked()
    docs, spec = split(tok)
    examples = {}
    crossing = []
    stages = json.loads((ROOT / "counter-screen.json").read_text())
    output = []
    check = []
    for rec in stages["records"]:
        i, c = rec["i"], rec["cap"]
        positions = spec["dev"]["rows"][i]["positions"]
        stats = {k: Counter() for k in METHODS}
        before = {}
        for side, raw in zip(("before", "after"), docs["dev"][i], strict=True):
            info = rec[side]
            w = verify(filename(i, c, side), info["digest"]).read_bytes()
            pkt = read(w, p)
            trial = p["groups"][pkt["g"]]
            match = compatible(p, pkt)
            unique = match.sum(1) == 1
            right = (match & (trial == raw.ids[:, None])).any(1)
            check.append(
                dict(
                    i=i,
                    cap=c,
                    side=side,
                    n=len(trial),
                    unique=int(unique.sum()),
                    unique_correct=int((unique & right).sum()),
                    zero=int((match.sum(1) == 0).sum()),
                    edited=len(positions),
                    unique_edited=int((unique & right)[positions].sum()),
                )
            )
            choices = {}
            for k in METHODS:
                t = clock()
                label, base = flat(tag(w, k, False))
                assert label == k and base[32:] == w[32:]
                q, calls = probability(pkt, p, public, label)
                elapsed = clock() - t
                assert np.isfinite(q).all() and np.allclose(q.sum(1), 1)
                ids = trial[np.arange(len(q)), q.argmax(1)]
                choices[k] = ids
                yes = ids == raw.ids
                if k in info["outcomes"]:
                    assert np.flatnonzero(~yes).tolist() == info["outcomes"][k]["wrong"]
                stats[k].update(
                    n=len(yes),
                    correct=int(yes.sum()),
                    edited=len(positions),
                    edit_correct=int(yes[positions].sum()),
                    calls=calls,
                    solve_s=elapsed,
                )
                if side == "before":
                    before[k] = yes
                else:
                    both = before[k] & yes
                    stats[k].update(
                        paired=int(both.sum()), paired_edited=int(both[positions].sum())
                    )
            field = choices["field"] == raw.ids
            direct = choices["fast"] == raw.ids
            masks = dict(
                field_only=field & ~direct,
                direct_only=direct & ~field,
                both=direct & field,
                neither=~direct & ~field,
            )
            crossing.append(
                dict(i=i, cap=c, side=side, **{k: int(v.sum()) for k, v in masks.items()})
            )
            for key, mask in masks.items():
                if key == "both" or key in examples or not mask.any():
                    continue
                j = int(np.flatnonzero(mask)[0])
                samples = {k: decoded(tok, word[j : j + 1])[:22] for k, word in choices.items()}
                region = pkt["g"][j]
                examples[key] = dict(
                    i=i,
                    cap=c,
                    side=side,
                    j=j,
                    region=int(region),
                    visits=int((pkt["g"] == region).sum()),
                    true=decoded(tok, raw.ids[j : j + 1])[:22],
                    hits=int(match[j].sum()),
                    signs=int((pkt["signs"][j] != 0).sum()),
                    choices=samples,
                )
        output.extend(dict(i=i, cap=c, method=k, **dict(item)) for k, item in stats.items())
        print(c, i, round(clock() - start, 1), flush=True)
    save_csv(ROOT / "counter-stage-modes.csv", output)
    save_csv(ROOT / "counter-stage-unique.csv", check)
    save_json(ROOT / "counter-stage-examples.json", dict(examples=examples, crossing=crossing))
    tests = []
    for cap in sorted(set(r["cap"] for r in output)):
        w = draws(np.arange(7), 35192 + cap)
        for key in ("correct", "paired", "paired_edited"):
            scores = {}
            for mode in METHODS:
                rows = [x for x in output if x["cap"] == cap and x["method"] == mode]
                assert [x["i"] for x in rows] == list(range(7))
                count = w @ np.array([x["edited" if key == "paired_edited" else "n"] for x in rows])
                hits = w @ np.array([x[key] for x in rows])
                scores[mode] = (100 if key == "correct" else 200) * hits / count
            tests.append(dict(cap=cap, outcome=key, **gain(scores, "field", METHODS[:-1], 1, 6)))
    save_csv(ROOT / "counter-stage-checks.csv", tests)


if __name__ == "__main__":
    main()
