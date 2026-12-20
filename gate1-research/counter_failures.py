"""Audit date failures after a complete cap, keeping one row per prompt, including duplicates."""

import argparse
import json
from collections import Counter

from counter_data import split
from counter_report import ALL, RIVALS, SIDES, arm, collect
from drop_data import align
from surface_fit import ROOT, checked
from surface_grade import decoded

from common import digest, save_csv, save_json


def entry(row, mode, j, span):
    a, b = span
    sites = [t for t, k in enumerate(row["positions"]) if a <= k < b]
    if len(sites) != 1:
        raise ValueError("Nonunique year in target")
    t = sites[0]
    pair = [arm(row["sides"][s], mode) for s in SIDES]
    trace = [v["trace"][j] for v in pair]
    if trace[0]["qid"] != trace[1]["qid"]:
        raise ValueError("Different question")
    success = all(v["verified"] for v in trace)
    correct_date = all(x["edits"][t] for x in pair)
    exact_words = all(x["tokens"] == x["top1"] for x in pair)
    exact_states = all(x["sse"] == 0 for x in pair)
    if success and not correct_date:
        raise ValueError("Verified answer with wrong date")
    errors = [s for s, q in zip(SIDES, trace, strict=True) if not q["verified"]]
    reason = (
        "both"
        if success
        else "date_missing"
        if not correct_date
        else "all_exact"
        if exact_words and exact_states
        else "words_exact"
        if exact_words
        else "date_only_known"
    )
    return dict(
        i=row["i"],
        j=j,
        method=mode,
        qid=trace[0]["qid"],
        site=row["positions"][t],
        before=int(trace[0]["verified"]),
        after=int(trace[1]["verified"]),
        paired=int(success),
        same_range=int(trace[0]["range"] == trace[1]["range"]),
        target_date=int(correct_date),
        all_words=int(exact_words),
        all_states=int(exact_states),
        label=reason,
        wrong_side=",".join(errors),
    )


def example(row, j, docs, tok, modes):
    item = dict(i=row["i"], j=j, question=docs[0].question_rows[j]["question"][:160])
    for s, doc in zip(SIDES, docs, strict=True):
        q = doc.question_rows[j]
        a, b = q["spans"][0]
        part = dict(
            expected=[a, b],
            answer=decoded(tok, doc.ids[a:b])[:32],
            excerpt=decoded(tok, doc.ids[max(0, a - 6) : b + 6])[:95],
            readers={},
        )
        for name in dict.fromkeys(modes):
            r = arm(row["sides"][s], name)
            t = r["trace"][j]
            if t["qid"] != q["qid"]:
                raise ValueError("Incorrect alignment")
            x, y = t["range"]
            record = dict(
                interval=[x, y],
                ok=int(t["verified"]),
                wrong_count=r["tokens"] - r["top1"],
                state_exact=int(r["sse"] == 0),
            )
            if r["top1"] == r["tokens"] or t["verified"]:
                record["read"] = decoded(tok, doc.ids[x:y])[:48]
            elif (
                r.get("miss")
                and r["miss"]["qid"] == q["qid"]
                and r["miss"]["expected"] == [a, b]
                and r["miss"]["interval"] == [x, y]
            ):
                record["read"] = r["miss"]["predicted"]
                record["at_target"] = r["miss"]["read"]
            else:
                record["read"] = None
            part["readers"][name] = record
        item[s] = part
    return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(768, 896))
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    scope = "dev" if args.dev else "held"
    stem = f"counter-{scope}-{args.cap}"
    path = ROOT / (stem + "-audit.json")
    audit = json.loads(path.read_text())
    if not args.dev and (
        audit["packets"] != 1360 or audit["questions"] != 263 or audit["pairs"] != 34
    ):
        raise ValueError("Run full scoring first")
    winner = audit["discordance"]["best"]
    src = collect(args.cap, archived=args.archived, dev=args.dev)
    tok = checked()
    seq = split(tok)[0][scope][: len(src)]
    totals = {key: Counter() for key in ALL}
    detail = []
    examples = {}
    for row, pair in zip(src, seq, strict=True):
        docs = [align(tok, d) for d in pair]
        for j, q in enumerate(docs[0].question_rows):
            obs = {key: entry(row, key, j, q["spans"][0]) for key in ALL}
            direct = any(obs[m]["paired"] for m in RIVALS)
            field = obs["field"]
            teacher = obs["teacher"]
            if field["label"] == "all_exact" and teacher["paired"]:
                raise ValueError("Exact wording and states changed a verified answer")
            for key, rec in obs.items():
                c = totals[key]
                c[rec["label"]] += 1
                c["dates"] += rec["target_date"]
                c["preserved"] += teacher["paired"] * rec["paired"]
                c["lost"] += teacher["paired"] * (1 - rec["paired"])
                c["gained"] += (1 - teacher["paired"]) * rec["paired"]
                c["exclusive"] += int(rec["paired"] and not direct)
                if rec["qid"] != q["qid"]:
                    raise ValueError("Trace mismatch")
                if key in {"teacher", "field", winner, "selector"}:
                    detail.append(rec)
            cases = [field["label"]]
            if field["paired"] != obs[winner]["paired"]:
                cases.append("field" if field["paired"] else "rival")
            if field["paired"] != teacher["paired"]:
                cases.append("gained" if field["paired"] else "lost")
            if field["paired"] and not direct:
                cases.append("exclusive")
            for key in cases:
                if key not in examples:
                    examples[key] = example(
                        row, j, docs, tok, ("teacher", "field", winner, "selector")
                    )
    for m in ALL:
        if (
            sum(
                totals[m][k]
                for k in ("both", "date_missing", "all_exact", "words_exact", "date_only_known")
            )
            != audit["questions"]
        ):
            raise ValueError("Question count changed")
    if totals["field"]["exclusive"] != audit["discordance"]["counts"]["exclusive"]:
        raise ValueError("Competition changed")
    save_json(
        ROOT / (stem + "-failures.json"),
        dict(source=digest(path), best=winner, totals=totals, examples=examples),
    )
    save_csv(ROOT / (stem + "-questions.csv"), detail)
    print("checked", len(src), audit["questions"])


if __name__ == "__main__":
    main()
