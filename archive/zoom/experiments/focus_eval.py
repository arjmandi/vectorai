"""Does expanding the same source location recover a fully annotated answer span?"""

import json
import time

import numpy as np
import orjson

from src.answer_form import matches, requested
from src.book import Edition
from src.data import CACHE, OUT
from src.flow import penalty, replay
from src.focus import expand
from src.read import END, START

from .common import Trial, bootstrap, write


def run():
    t = Trial("test")
    truth = {
        q["id"]: [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in q["answers"]]
        for doc in orjson.loads((CACHE / "dev.json").read_bytes())["data"]
        for p in doc["paragraphs"]
        for q in p["qas"]
    }
    w, _ = replay(t.p, np.maximum(-16, penalty(t.o, 1, 13, 0.5)))
    rows = []
    values = []
    rng = np.random.default_rng(11623)
    for i, j in enumerate(w):
        a, b = t.o[i, j, [START, END]].astype(int)
        idx = t.rows[i]
        page = t.data.docs[t.ids[i, j]]
        gold = truth[t.data.ids[idx]]
        label = t.hit[i, j]
        assert a < b and 0 <= a and b <= len(page)
        left, right = expand(page, a, b)
        assert left <= a < b <= right
        half = right - left
        center = (a + b - half) // 2
        q = max(0, min(len(page) - half, center))
        z = rng.integers(len(page) - half + 1)
        views = {
            "quote": (a, b),
            "sentence": expand(page, a, b, False),
            "linked": (left, right),
            "centered": (q, q + half),
            "random": (z, z + half),
            "paragraph": (0, len(page)),
        }
        for name, (u, v) in views.items():
            text = page[u:v]
            values.append(
                dict(
                    method=name,
                    row=i,
                    chars=len(text),
                    words=len(text.split()),
                    quote=int(u <= a and v >= b),
                    located=int(label),
                    covers=int(bool(label) and any(u <= x < y <= v for x, y in gold)),
                )
            )
    for name in views:
        group = [r for r in values if r["method"] == name]
        rows.append(
            dict(
                method=name,
                n=len(group),
                **{
                    k: np.mean([r[k] for r in group])
                    for k in ["chars", "words", "quote", "located", "covers"]
                },
            )
        )
    write("focus", rows)

    def vector(method):
        return np.array([r["covers"] for r in values if r["method"] == method])

    contrasts = []
    for name in views:
        delta, lo, hi = bootstrap(vector("linked") - vector(name), t.cluster)
        contrasts.append(dict(control=name, delta=delta, lo=lo, hi=hi))
    write("focus_paired", contrasts)
    print(rows)


def demo():
    edition = Edition(OUT / "library.vzb")
    record = json.loads((OUT / "library-example.json").read_text())
    block = []
    for a in record["qa"]:
        cite = a["citation"]
        assert edition.verify(cite)
        form = requested(a["question"])
        valid = matches(a["answer"], form)
        levels = [edition.focus(cite, i) for i in range(3)]
        block.append(
            dict(
                question=a["question"],
                raw=a["answer"],
                answer=a["answer"] if valid else "",
                expected=form,
                decline=not valid,
                reads=a["reads"],
                levels=levels,
            )
        )
    (OUT / "library-focus.json").write_text(json.dumps(block, indent=2, ensure_ascii=False) + "\n")
    cite = block[0]["levels"][0]["citation"]
    t = time.perf_counter()
    for _ in range(1000):
        edition.focus(cite, 1)
    print("focus microseconds", 1000 * (time.perf_counter() - t), flush=True)


if __name__ == "__main__":
    demo()
    run()
