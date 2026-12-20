"""What makes the inverse change a year? Analyze both already fitted measurement plans.

No fitting and no questions. Independent ablations on exactly the same numerical
input. Report likelihood, local frequency, count and attention log odds at the
initial state and endpoint for every mistaken first choice at an exchanged year.
"""

import argparse
import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from counter_angles import MODES, packet
from counter_data import split
from counter_reader import compatible
from counter_report import SIDES, collect
from counter_trial import names
from relation_law import Flow
from string_screen import small
from surface_fit import ROOT
from surface_grade import decoded

from common import digest, save_csv, save_json, verify

MAPS = ("prior", "copy", "text", "single", "frozen", "stack", "tied", "field")
CONTEXT = ("text", "single", "frozen", "stack", "tied", "field")


def terms(flow, q):
    # This is the logit decomposition of the next message, not the integrated probability.
    prior = flow.p0.clamp_min(1.0e-30).log()
    counts = flow.prior(q).clamp_min(1.0e-30).log()
    content = flow.message(q) * flow.weight
    return dict(
        observation=flow.like, frequency=prior, count_effect=counts - prior, attention=content
    )


def margins(guide, j, a, b):
    v = {k: float(x[j, a] - x[j, b]) for k, x in guide.items()}
    v.update(full=sum(v.values()))
    return v


def event(flow, doc, tok, j, row, side, writer, scores, guesses, prefix, final, ok):
    rows = flow.rows[j].numpy()
    truth = np.flatnonzero(rows == doc.ids[j])
    b = int(scores["field"][j].argmax())
    r = dict(
        i=row["i"],
        side=side,
        plan=writer,
        site=j,
        target=int(j in row["targets"]),
        truth=decoded(tok, doc.ids[j : j + 1]).strip(),
        field=decoded(tok, guesses["field"][j : j + 1]).strip(),
        alternatives=int(ok[j].sum()),
        group_size=int((flow.g == flow.g[j]).sum()),
    )
    r["answers"] = {k: decoded(tok, w[j : j + 1]).strip() for k, w in guesses.items()}
    if not len(truth):
        return dict(**r, in_region=False)
    if len(truth) != 1 or truth[0] == b:
        raise ValueError("Not a mistake")
    a = int(truth[0])
    old, new = [margins(v, j, a, b) for v in (prefix, final)]
    local = old["observation"] + old["frequency"]
    r.update(
        in_region=True,
        compatible=int(ok[j, a]),
        start=old,
        end=new,
        initial_adverse=int(local < 0),
        one_adverse=int(old["full"] < 0),
        correct_mass={k: float(q[j, a]) for k, q in scores.items()},
        wrong_mass={k: float(q[j, b]) for k, q in scores.items()},
    )
    return r


def record(row, ds, assets, scope):
    tok, p, public = assets
    _, folder = names(scope, row["i"], row["cap"])
    out = []
    errors = []
    for side, doc in zip(SIDES, ds, strict=True):
        if row["sides"][side]["uid"] != doc.uid:
            raise ValueError("Source mismatch")
        idx = row["positions"]
        for writer in MODES:
            buf, ref = packet(row, folder, side, writer)
            base = read(buf, p)
            ok = compatible(p, base)
            f = Flow(base, p, public)
            scores = {k: f.solve(k) for k in MAPS}
            prefix, final = terms(f, f.local), terms(f, scores["field"])
            guesses = {
                k: f.rows[torch.arange(len(doc.ids)), v.argmax(1)].numpy()
                for k, v in scores.items()
            }
            gold = doc.ids
            for key, guess in guesses.items():
                flags = guess == gold
                if key == writer and (
                    int(flags.sum()) != ref["initial_correct"]
                    or flags[idx].astype(int).tolist() != ref["first_edits"]
                ):
                    raise ValueError("Original predictions changed")
                for j in idx:
                    out.append(
                        dict(
                            i=row["i"],
                            side=side,
                            site=j,
                            target=int(j in row["targets"]),
                            plan=writer,
                            reader=key,
                            correct=int(flags[j]),
                            unique=int(ok[j].sum() == 1),
                        )
                    )
            for j in idx:
                if guesses["field"][j] != gold[j]:
                    errors.append(
                        event(f, doc, tok, j, row, side, writer, scores, guesses, prefix, final, ok)
                    )
    return out, errors


def count(table):
    lookup = {(r["i"], r["site"], r["plan"], r["reader"], r["side"]): r["correct"] for r in table}
    sites = sorted(set((r["i"], r["site"], r["target"]) for r in table))
    if len(lookup) != len(table) or len(lookup) != len(sites) * len(MODES) * len(MAPS) * 2:
        raise ValueError("Incomplete comparison")
    summary = []
    for w in MODES:
        for reader in MAPS:
            flags = np.array([[lookup[i, j, w, reader, s] for s in SIDES] for i, j, _ in sites])
            baseline = np.array([[lookup[i, j, w, "field", s] for s in SIDES] for i, j, _ in sites])
            target = np.array([z for _, _, z in sites])
            y = flags.prod(1)
            t = baseline.prod(1)
            summary.append(
                dict(
                    plan=w,
                    reader=reader,
                    positions=flags.size,
                    correct=int(flags.sum()),
                    pairs=len(sites),
                    both=int(y.sum()),
                    targets=int(target.sum()),
                    target_both=int(target @ y),
                    gained=int(y @ (1 - t)),
                    lost=int(t @ (1 - y)),
                    repaired=int((flags * (1 - baseline)).sum()),
                    broken=int(((1 - flags) * baseline).sum()),
                )
            )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(768, 896))
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    scope = "dev" if args.dev else "held"
    stem = f"counter-{scope}-{args.cap}"
    path = ROOT / f"{stem}-angle-summary.json"
    angles = json.loads(path.read_text())
    verify(ROOT / f"{stem}-audit.json", angles["source"])
    start = clock()
    torch.set_num_threads(1)
    seq = collect(args.cap, dev=args.dev)
    assets = small()[:3]
    docs = split(assets[0])[0][scope][: len(seq)]
    rows = []
    failures = []
    with torch.inference_mode():
        for i, (r, ds) in enumerate(zip(seq, docs, strict=True)):
            data, errors = record(r, ds, assets, scope)
            rows.extend(data)
            failures.extend(errors)
            print(i + 1, len(seq), round(clock() - start, 1), flush=True)
    table = count(rows)
    for x in angles["summary"]:
        a = next(t for t in table if x["writer"] == t["plan"] and x["reader"] == t["reader"])
        if x["correct"] != a["both"] or x["target_correct"] != a["target_both"]:
            raise ValueError("Deployment totals changed")
    save_csv(ROOT / f"{stem}-messages.csv", rows)
    save_csv(ROOT / f"{stem}-message-summary.csv", table)
    save_json(
        ROOT / f"{stem}-message-errors.json",
        dict(
            source=digest(path),
            errors=failures,
            seconds=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
