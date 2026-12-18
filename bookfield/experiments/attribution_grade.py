"""Grade sealed book predictions. Preserve the 72-question and 84,765-position denominators."""

import sys

import numpy as np
from tokenizers import Tokenizer

from src.values import load_values

from .attribution import (
    NEGATION,
    NODES,
    check,
    combined,
    compare,
    decisions,
    get,
    passage_masks,
    ranks,
    report,
    verify_plan,
)
from .common import BOOKS, OUT, read, supports

TITLES = (*BOOKS, "both")
CONTROL = dict(context="equilibrium", response="direct")
PAIR = (
    ("draw33", "draw2"),
    ("draw65537", "draw33"),
    ("draw33", "analytic33"),
    ("draw65537", "analytic65537"),
)
BASE = dict(
    context=(
        ("draw33", "equilibrium"),
        ("equilibrium", "weighted"),
        ("draw33", "weighted"),
        ("weighted", "cosine"),
    ),
    response=(("draw33", "direct"), ("direct", "teacher"), ("draw33", "teacher")),
)
WORDS = (
    ("learned33", "learned2"),
    ("learned65537", "learned33"),
    ("learned33", "equilibrium"),
    ("learned33", "identity"),
    ("frozen", "identity"),
    ("frozen", "learned33"),
)
HITS = ("any1", "any3", "all3", "any10", "same3", "certified")


def vector(rows, key):
    return np.asarray([i[key] for i in rows])


def pairtable(rows, panel, metric, pairs, values):
    for first, second in pairs:
        compare_lists = [[values[b][key] for b in BOOKS] for key in (first, second)]
        rows.append(
            dict(panel=panel, measure=metric, first=first, second=second, **compare(*compare_lists))
        )


def targets(b):
    ref = get("reference_" + b)
    scores = get("compressed_" + b)
    scores["teacher"] = ref["teacher"]
    return dict(response=scores, context=get("context_" + b)), ref


def prior_check(b, grades, ref, q):
    # Every old per-head solver error uses that head's own fitted output as denominator.
    for r in read("all_grids"):
        if r["book"] != b:
            continue
        j = int(r["head"])
        tag = ("draw" if r["model"] == "ddim" else "analytic") + r["nodes"]
        for key, source in (("relative", "full"), ("solver", "direct")):
            val = (ref[f"{source}_{tag}"][j] / ref[source][j]) ** 0.5
            check(abs(val - float(r[key])) < 2e-6, b, j, tag, val, r[key])
    for r in read("downstream"):
        if r["book"] == b and r["method"] == "flow_projected":
            compare_rank(grades["response"]["draw33"], r)
    for r in read("grids"):
        if r["book"] != b or int(r["nodes"]) not in NODES:
            continue
        tag = ("draw" if r["model"] == "diffusion" else "analytic") + r["nodes"]
        compare_rank(grades["context"][tag], r)
    for r in read("stress"):
        if r["book"] != b or int(r["nodes"]) not in NODES:
            continue
        tag = ("draw" if r["method"] == "ddim" else "analytic") + r["nodes"]
        compare_rank(grades["context"][tag], r)
    matching = dict(
        diffusion="draw33", projected="cosine", gradient_exact="equilibrium", weighted="weighted"
    )
    n = 0
    for r in read("ranks"):
        if r["book"] == b and r["method"] in matching:
            actual = grades["context"][matching[r["method"]]][int(r["question"]) - 1]
            check(int(r["rank"]) == actual["rank"] and r["top3"] == actual["ids"], r)
            n += 1
    check(n == 4 * q, b, n)


def compare_rank(rows, receipt):
    for key in (1, 3, 10):
        check(sum(m[f"any{key}"] for m in rows) == int(receipt[f"hit{key}"]), receipt)
    check(abs(np.mean(1 / vector(rows, "rank")) - float(receipt["mrr"])) < 1e-8, receipt)


def search(grades, refs, comparisons, mode):
    summary, detail = [], []
    for panel, ctrl in CONTROL.items():
        keys = list(grades[BOOKS[0]][panel])
        for method in keys:
            for title in TITLES:
                active = BOOKS if title == "both" else (title,)
                part = [r for b in active for r in grades[b][panel][method]]
                if title != "both":
                    detail.extend(
                        dict(
                            panel=panel,
                            book=title,
                            method=method,
                            question=i + 1,
                            **{k: round(v, 10) if type(v) is float else v for k, v in row.items()},
                        )
                        for i, row in enumerate(part)
                    )
                rel = dict(full_error="", fitted_error="")
                if panel == "response" and method != "teacher":
                    for k, name in (("full_error", "full"), ("fitted_error", "direct")):
                        den = sum(refs[b][name].sum() for b in active)
                        num = sum(refs[b][f"{name}_{method}"].sum() for b in active)
                        rel[k] = f"{100 * (num / den) ** 0.5:.8f}"
                summary.append(
                    dict(
                        panel=panel,
                        method=method,
                        book=title,
                        n=len(part),
                        **{k: int(vector(part, k).sum()) for k in HITS},
                        mrr=f"{np.mean(1 / vector(part, 'rank')):.9f}",
                        agreement_with=ctrl,
                        **rel,
                    )
                )
        for metric in ("any1", "any3", "all3"):
            values = {
                b: {k: vector(rows, metric) for k, rows in grades[b][panel].items()} for b in BOOKS
            }
            pairtable(comparisons, panel, metric, PAIR + BASE[panel], values)
    report("search", summary, mode)
    report("questions", detail, mode)


def tokens(b):
    truth, offsets = load_values(b)
    data = get("words_" + b)
    check(np.array_equal(offsets, data.pop("offsets")))
    ix = np.sort(np.random.default_rng(433).choice(len(truth), 2048, replace=False))
    for row in read("word_grids"):
        if row["book"] != b:
            continue
        tag = "equilibrium" if row["nodes"] == "0" else "learned" + row["nodes"]
        if tag in data:
            check((data[tag][ix] == truth[ix]).sum() == int(row["matches"]), tag)
            check((data[tag][ix] == data["learned33"][ix]).sum() == int(row["same33"]), tag)
    for row in read("full_inversion"):
        if row["book"] == b:
            tag = "identity" if row["method"] == "identity" else "learned33"
            check((data[tag] == truth).sum() == int(row["correct"]), row)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    neg = [tok.token_to_id(t) for t in NEGATION]
    check(len(set(neg)) == 7 and None not in neg)
    tables = {}
    summaries = []
    for tag, pred in data.items():
        m = passage_masks(pred, truth, offsets, neg)
        tables[tag] = m
        mask = m["target"]
        summaries.append(
            dict(
                method=tag,
                book=b,
                n=len(truth),
                correct=int(m["tokens"].sum()),
                negative=int(mask.sum()),
                kept=int(m["tokens"][mask].sum()),
                omitted=int(m["removed"].sum()),
                substituted=int(m["substituted"].sum()),
                extra=int(m["inserted"].sum()),
                changed33=int((pred != data["learned33"]).sum()),
                paragraphs=len(offsets) - 1,
                intact=int(m["clean"].sum()),
                negative_clean=int(m["negative_clean"].sum()),
            )
        )
    return tables, summaries


def add_both(rows, index):
    output = []
    for group in dict.fromkeys(r[index] for r in rows):
        pair = [r for r in rows if r[index] == group]
        check([r["book"] for r in pair] == BOOKS)
        output.extend(pair)
        output.append(
            {
                k: (group if k == index else "both" if k == "book" else v + pair[1][k])
                for k, v in pair[0].items()
            }
        )
    return output


def word_tables(tables, stats, comparisons, mode):
    for metric in ("tokens", "negative", "clean", "negative_clean"):
        values = {
            b: {
                k: (m["tokens"][m["target"]] if metric == "negative" else m[metric])
                for k, m in tables[b].items()
            }
            for b in BOOKS
        }
        pairtable(comparisons, "words", metric, WORDS, values)
    output = add_both(stats, "method")
    for row in output:
        check(row["kept"] + row["omitted"] + row["substituted"] == row["negative"])
        if row["book"] == "both":
            check(row["n"] == 84765 and row["negative"] == 785)
    report("words", output, mode)


def joint(choices, tables, comparisons, mode):
    rows, detail = [], []
    variants = [
        *((f"fixed_{x}", "draw33", x) for x in tables[BOOKS[0]]),
        *((f"both_{r}", f"draw{r}", f"learned{r}") for r in NODES),
        ("both_exact", "equilibrium", "equilibrium"),
        ("both_direct", "weighted", "identity"),
        ("weighted_frozen", "weighted", "frozen"),
    ]
    outputs = {}
    for b in BOOKS:
        outputs[b] = {}
        for tag, search, word in variants:
            ids = ranks(choices[b]["context"][search])[:, :3]
            data = combined(ids, supports(b), tables[b][word])
            outputs[b][tag] = data
            detail.extend(
                dict(book=b, method=tag, question=i + 1, **row) for i, row in enumerate(data)
            )
            rows.append(
                dict(
                    method=tag,
                    book=b,
                    n=len(data),
                    **{k: int(vector(data, k).sum()) for k in data[0]},
                )
            )
    pairs = (
        ("both_33", "both_2"),
        ("both_65537", "both_33"),
        ("both_33", "both_direct"),
        ("both_33", "both_exact"),
        ("fixed_learned33", "fixed_identity"),
        ("fixed_learned33", "fixed_frozen"),
        ("fixed_learned65537", "fixed_learned33"),
    )
    for metric in ("exact", "protected", "protected_negative"):
        values = {}
        for b in BOOKS:
            values[b] = {}
            for tag, data in outputs[b].items():
                eligible = (
                    [r for r in data if r["eligible"]] if metric == "protected_negative" else data
                )
                values[b][tag] = vector(eligible, metric)
        pairtable(comparisons, "joint", metric, pairs, values)
    report("joint", add_both(rows, "method"), mode)
    report("joint_questions", detail, mode)


def run(mode):
    verify_plan()
    comparisons, stats = [], []
    grades, tables, refs, choices = {}, {}, {}, {}
    for b in BOOKS:
        choices[b], refs[b] = targets(b)
        g = supports(b)
        check(len(g) == 36)
        grades[b] = {
            panel: {k: decisions(val, pool[CONTROL[panel]], g) for k, val in pool.items()}
            for panel, pool in choices[b].items()
        }
        prior_check(b, grades[b], refs[b], len(g))
        tables[b], summary = tokens(b)
        stats.extend(summary)
    search(grades, refs, comparisons, mode)
    word_tables(tables, stats, comparisons, mode)
    joint(choices, tables, comparisons, mode)
    report(
        "comparisons",
        [
            {k: (f"{v:.9f}" if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}
            for row in comparisons
        ],
        mode,
    )
    print(mode, "two books", len(comparisons), "paired comparisons", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
