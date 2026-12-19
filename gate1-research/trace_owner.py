"""Verify the composition improvement and trace observed failure cases."""

import numpy as np
from factor_lab import ROOT, heads
from memory_fit import targets
from owner_code import predecessor, read, solve

from common import save_json
from evaluate import predict, score_facts
from interpreter import answer, decode
from stories import group_ids, parse, questions, text


def run():
    head, w = heads()
    out = {}
    for task in (2, 5, 9):
        y = targets(task, "test")
        with np.load(ROOT / "tmp" / f"owner{task}.npz") as f:
            model = dict(f)
        lines = text(task, "test")
        facts = list(map(parse, lines))
        qs = questions(task, "test")
        ids = group_ids(task, "test")

        def check(z, qs=qs, facts=facts, lines=lines):
            pred = decode(z, head)
            r = predict(pred, qs)
            s = score_facts(pred, facts, qs, r)
            return s, [
                (
                    int(i),
                    vars(qs[i]),
                    r[i],
                    [
                        (int(j), lines[j], pred[j])
                        for j in sorted(set(qs[i].support + r[i].evidence))
                    ],
                )
                for i in np.flatnonzero(s[:, 3] == 0)
            ]

        teacher = check(y)
        results = out[task] = dict(
            teacher_strict=int(teacher[0][:, 3].sum()), teacher_failures=teacher[1][:3]
        )
        packet = (ROOT / "tmp" / f"{task}-scan.owner").read_bytes()
        z = solve(packet, model)
        scan = decode(z, head)
        result = check(z)
        results["scan_failures"] = result[1][:3]
        results["denied_rows"] = sum(f.verb == "deny" for f in facts)
        results["lost_denials"] = sum(
            a.verb == "deny" and a != b for a, b in zip(facts, scan, strict=True)
        )
        results["false_denials"] = sum(
            a.verb != "deny" and b.verb == "deny" for a, b in zip(facts, scan, strict=True)
        )
        if task != 9:
            sites, _ = read(packet, model)
            pred, dist = predecessor(sites)
            one = decode(solve((ROOT / "tmp" / f"{task}-one.owner").read_bytes(), model), head)
            dynamic = solve((ROOT / "tmp" / f"{task}-ode.owner").read_bytes(), model)
            results["identical_states"] = bool(np.array_equal(z, dynamic))
            J = np.flatnonzero(dist)
            results["links_crossing_story"] = int((ids[J] != ids[pred[J, 0]]).sum())
            seq = []
            i = int(dist.argmax())
            while True:
                seq.append([i, lines[i], one[i], scan[i]])
                if dist[i] == 0:
                    break
                i = int(pred[i, 0])
            results["longest"] = seq[::-1]
            for q in qs:
                r = answer(one, q.question, q.prefix)
                full = answer(scan, q.question, q.prefix)
                if r.answer != q.answer and full.answer == q.answer and dist[q.support[0]] >= 2:
                    results["one_failure"] = [vars(q), r, full, lines[q.support[0]]]
                    break
        print(
            task,
            results["teacher_strict"],
            results["scan_failures"][:1],
            results.get("one_failure"),
        )
    save_json(ROOT / "owner-trace.json", out)


if __name__ == "__main__":
    run()
