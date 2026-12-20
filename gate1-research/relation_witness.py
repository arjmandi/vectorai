"""One replay per first discordance type in a complete panel. Diagnostic interventions only."""

import argparse
import json
import resource
from time import perf_counter as clock

import numpy as np
from drop_data import align
from drop_grade import grade
from relation_assets import shared
from relation_blocks import collection
from relation_full import restore
from relation_head import Head
from relation_report import collect
from relation_trial import names
from surface_fit import ROOT
from surface_grade import decoded
from surface_map import project
from surface_public import nearest

from common import save_json, verify

ORDER = (
    "exclusive",
    "field_only",
    "direct_only",
    "reference_lost_same",
    "reference_lost_shift",
    "reference_gain",
)


def recovered(assets, row, key, cap):
    m, _, p, d, static, nets, public = assets
    _, folder = names("held", row["i"], cap)
    record = row["outcomes"][key]
    b = verify(folder / key, record["sha256"]).read_bytes()
    if len(b) != cap:
        raise ValueError("Wrong length")
    y, _, _ = restore(b, m, p, static, nets, public)
    u, _, _ = project(y, m, p, d)
    return nearest(u, d)


def witness(assets, head, doc, row, ex, cap):
    tok = assets[1]
    q = doc.question_rows[ex["j"]]
    if q["qid"] != ex["qid"] or row["uid"] != doc.uid:
        raise ValueError("Changed document")
    sub = type(doc)(doc.text, doc.ids, [q], doc.uid, doc.group)
    other = ex["direct_method"]

    def read(z):
        pos = head.spans(tok, z, [q["question"]])
        a, b = pos[0]
        trace = grade(sub, tok, z, pos)["trace"][0]
        return dict(answer=decoded(tok, z[a:b])[:64], trace=trace)

    attempts = {}
    for key in ("field", other):
        z = recovered(assets, row, key, cap)
        base = row["outcomes"][key]
        miss = np.flatnonzero(z != doc.ids)
        if len(doc.ids) - len(miss) != base["top1"]:
            raise ValueError("Wrong reconstruction")
        reply = read(z)
        recorded = base["trace"][ex["j"]]
        # Single-prompt replay can change MLX batch shapes. Record any instability explicitly.
        observed = dict(
            stable=reply["trace"] == recorded,
            raw=reply,
            recorded=recorded,
            errors=len(miss),
            packet=base["sha256"],
        )
        target = row["teacher"]["trace"][ex["j"]]
        if target["verified"]:
            a, b = target["range"]
            observed.update(
                expected=decoded(tok, doc.ids[a:b])[:64],
                at_target=decoded(tok, z[a:b])[:64],
                span=[a, b],
                target_changed=bool((doc.ids[a:b] != z[a:b]).any()),
            )
            interventions = {}
            for radius in (0, 8, 48):
                lo, hi = max(a - radius, 0), min(b + radius, len(z))
                fixes = miss[(miss >= lo) & (miss < hi)]
                fixed = z.copy()
                fixed[lo:hi] = doc.ids[lo:hi]
                counter = read(fixed) if len(fixes) else reply
                interventions[str(radius)] = dict(
                    count=len(fixes),
                    result=counter,
                    changes=[
                        dict(
                            j=int(j),
                            before=decoded(tok, z[j : j + 1])[:28],
                            after=decoded(tok, doc.ids[j : j + 1])[:28],
                        )
                        for j in fixes[:6]
                    ],
                )
            observed.update(interventions=interventions)
        attempts[key] = observed
    return dict(
        i=ex["i"],
        j=ex["j"],
        qid=ex["qid"],
        prompt=ex["prompt"],
        answers=ex["answers"],
        teacher=row["teacher"]["trace"][ex["j"]],
        rival=other,
        attempts=attempts,
        full_words=read(doc.ids),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(2048, 1792))
    args = parser.parse_args()
    start = clock()
    cap = args.cap
    cases = collect(cap)
    prefix = f"relation-held-{cap}-"
    diagnostic = json.loads((ROOT / (prefix + "evidence.json")).read_text())
    examples = diagnostic["examples"]
    assets = shared()
    tok = assets[1]
    head = Head(assets[0])
    docs = collection(tok)[0]["held"]
    results = []
    for category in ORDER:
        if category not in examples:
            continue
        ex = examples[category]
        same = next((x for x in results if x["i"] == ex["i"] and x["j"] == ex["j"]), None)
        if same is not None:
            same["events"].append(category)
            continue
        i = ex["i"]
        doc = align(tok, docs[i])
        result = witness(assets, head, doc, cases[i], ex, cap)
        result["events"] = [category]
        results.append(result)
        print(category, i, round(clock() - start, 1), flush=True)
    total = sum(len(r["attempts"]) for r in results)
    stable = sum(o["stable"] for r in results for o in r["attempts"].values())
    save_json(
        ROOT / (prefix + "witnesses.json"),
        dict(
            cap=cap,
            stable=stable,
            reads=total,
            cases=results,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_mlx=head.peak(),
            elapsed_s=clock() - start,
        ),
    )
    print("checked", stable, total)


if __name__ == "__main__":
    main()
