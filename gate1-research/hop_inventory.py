"""Only corpus checks on MuSiQue-Ans. Preserve every supplied paragraph in order."""

import json
import re
import unicodedata
from collections import Counter
from hashlib import sha256
from time import perf_counter as clock

import numpy as np
from surface_fit import ROOT, checked, encode

from common import ZOOM, save_json, verify

DATA = ZOOM / "tmp/musique.jsonl"
SHA = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"


def rows():
    with verify(DATA, SHA).open() as f:
        for x in f:
            yield json.loads(x)


def normalize(s):
    return " ".join(unicodedata.normalize("NFC", s).casefold().split())


def hashed(s):
    return sha256(s.encode()).hexdigest()


def document(r):
    parts = r["paragraphs"]
    if [a["idx"] for a in parts] != list(range(len(parts))):
        raise ValueError("Nonsequential paragraph number")
    return "\n\n".join(z["title"] + "\n" + z["paragraph_text"] for z in parts)


def distribution(a):
    return {str(k): float(np.percentile(a, k)) for k in (0, 5, 10, 25, 50, 75, 90, 95, 100)}


def describe(row):
    d = row["question_decomposition"]
    q = [x["question"] for x in d]
    parts = row["paragraphs"]
    selected = [
        (
            parts[x["paragraph_support_idx"]]["title"]
            + "\n"
            + parts[x["paragraph_support_idx"]]["paragraph_text"]
        )
        for x in d
    ]
    answer = [x["answer"] for x in d]
    ok = [v in p for v, p in zip(answer, selected, strict=True)]
    folded = [normalize(v) in normalize(p) for v, p in zip(answer, selected, strict=True)]
    typed = [">>" in t for t in q]
    supports = set(t["paragraph_support_idx"] for t in d)
    flagged = {x["idx"] for x in parts if x["is_supporting"]}
    chain = all(f"#{j}" in q[j] for j in range(1, len(q)))
    links = [re.findall(r"#([0-9]+)", s) for s in q]
    return dict(
        n=len(d),
        answerable=row["answerable"],
        support_markers=supports == flagged,
        exact_support=all(ok),
        folded_support=all(folded),
        all_typed=all(typed),
        any_typed=any(typed),
        final_step=answer[-1] == row["answer"],
        chain=chain,
        full=len(parts) == 20,
        sequential=all(0 < int(u) <= j for j, t in enumerate(links) for u in t),
        distinct=len(supports) == len(d),
    )


def main():
    start = clock()
    tok = checked()
    totals = Counter()
    num = Counter()
    lengths = []
    sizes = []
    types = Counter()
    table = []
    seen = set()
    paragraphs = Counter()
    for i, r in enumerate(rows()):
        txt = document(r)
        z = describe(r)
        k = z.pop("n")
        num[k] += 1
        totals.update(z)
        group = hashed(normalize(txt))
        seen.add(group)
        paragraphs.update({hashed(normalize(a["paragraph_text"])) for a in r["paragraphs"]})
        try:
            n = len(encode(tok, txt))
        except ValueError:
            totals["control_symbol"] += 1
            n = len(tok.encode(txt, add_special_tokens=False).ids)
        lengths.append(n)
        sizes.append(len(txt.encode()))
        for step in r["question_decomposition"]:
            t = step["question"]
            if ">>" in t:
                types[t.split(">>")[-1].strip()] += 1
        table.append((i, k, n, z))
        if (i + 1) % 500 == 0:
            print(i + 1, round(clock() - start, 1), flush=True)
    if len(table) != 2417:
        raise ValueError("Corpus length changed")
    caps = []
    for bound in (1000, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048, 2304, 2560, 3072, 4096):
        items = [z for _, _, n, z in table if n <= bound]
        caps.append(
            dict(
                limit=bound,
                count=len(items),
                typed=sum(s["all_typed"] for s in items),
                chain=sum(s["chain"] for s in items),
                visible=sum(s["exact_support"] for s in items),
                recurrence=sum(s["any_typed"] for s in items),
            )
        )
    save_json(
        ROOT / "hop-inventory.json",
        dict(
            source=SHA,
            records=len(table),
            documents=len(seen),
            paragraphs=len(paragraphs),
            reused=sum(x > 1 for x in paragraphs.values()),
            counts=dict(totals),
            steps=dict(num),
            length=distribution(lengths),
            bytes=distribution(sizes),
            caps=caps,
            relations=types.most_common(24),
            elapsed_s=clock() - start,
        ),
    )
    print(len(table), round(clock() - start, 2), flush=True)


if __name__ == "__main__":
    main()
