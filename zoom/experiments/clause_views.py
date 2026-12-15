"""Evidence displays, support ceilings and paired document differences.

A score under 'restricted' uses only displayed logits. Their encoder still saw context.
"""

import json
import sys
import time

import numpy as np

from experiments.clause_calibrate import DEST, outfile
from experiments.clause_inference import write
from src.clause_data import read
from src.obligation import ASSOCIATIONS, transitions
from src.show_evidence import AUX, CAPS, DIRECT, MAIN, many, restricted


def stats(book, answers):
    def sum_docs(a):
        return np.add.reduceat(a, book.ptr[:-1])

    y = answers.marked
    prev = np.roll(y, 1, axis=0)
    prev[book.ptr[:-1]] = False
    tag = answers.tag
    count = sum_docs(y)
    assert np.array_equal(count > 0, tag != 0)
    return dict(
        pos=tag != 0,
        c=tag == 2,
        e=tag == 1,
        multi=count > 1,
        gaps=sum_docs(y & ~prev) > 1,
        cue=sum_docs(y & book.cues[:, None]) > 0,
        n=count,
        fee=sum_docs(y * book.words[:, None]),
    )


def details(book, a, data, marked, views, axis, show=True):
    cap = np.array(CAPS[axis])[:, None, None]

    def sum_docs(x):
        return np.add.reduceat(x, book.ptr[:-1], axis=1)

    words = sum_docs(views * book.words[None, :, None])
    count = sum_docs(views)
    captures = sum_docs(views & a.marked[None])
    need = marked["n"][None]
    complete = captures == need
    enough = (marked["fee"] if axis == "word" else marked["n"])[None] <= cap
    assert np.all((words if axis == "word" else count) <= cap)
    if np.any(complete & ~enough):
        raise AssertionError("Impossible completion")
    correct = np.broadcast_to(data["guess"] == a.tag, words.shape)
    mentioned = np.broadcast_to(data["guess"] != 0, words.shape)
    withdrawn = np.zeros_like(words, bool)
    withdrawn[1:] = sum_docs(views[:-1] & ~views[1:]) > 0
    restricted_ok = np.full_like(words, np.nan, dtype=float)
    if show:
        plain = restricted(book, views, data["raw"], data["polarity"])
        restricted_ok = (plain == a.tag).astype(float)
    wasted = np.where(marked["pos"][None], 0, words)
    return dict(
        words=words,
        count=count,
        partial=captures / np.maximum(1, need),
        first=captures > 0,
        complete=complete,
        correct=correct,
        joint=correct & complete,
        possible=enough,
        withdrawn=withdrawn,
        visible=restricted_ok,
        visible_joint=complete * restricted_ok,
        claim=mentioned,
        filtered_words=words * mentioned,
        filtered_complete=complete & mentioned,
        unused_words=wasted,
        conditional=correct & enough,
    )


def ratios(info):
    return {
        "mentioned": info["pos"],
        "all": np.ones_like(info["pos"]),
        "none": ~info["pos"],
        "multi": info["multi"],
        "gaps": info["gaps"],
        "cue": info["cue"],
        "contra": info["c"],
        "entail": info["e"],
    }


def tables(model, name, axis, info, x, seconds):
    results = []
    for group, mask in ratios(info).items():
        if not mask.any():
            continue
        coords = {k: v[:, mask].mean(axis=-1) for k, v in x.items()}
        for i, k in enumerate((*CAPS[axis], "mean")):
            r = dict(
                model=model,
                rule=name,
                axis=axis,
                group=group,
                level=k,
                n=int(mask.sum()),
                docs=int(mask.any(axis=1).sum()),
                make_s=seconds,
            )
            r.update({t: (v[i] if isinstance(k, int) else v.mean()) for t, v in coords.items()})
            results.append(r)
    return results


def paired(a, b, mask, idx):
    den = mask.sum(-1)
    diff = (np.asarray(a, float) - np.asarray(b, float)) * mask[None]
    num = diff.sum(-1)
    num = np.vstack([num, num.mean(0)])
    bot = idx @ den
    sample = (idx @ num.T)[bot > 0] / bot[bot > 0, None]
    q = np.quantile(sample, [0.0125, 0.025, 0.975, 0.9875], axis=0)
    return num.sum(-1) / den.sum(), q


def comparison(model, name, axis, info, x, controls, idx):
    result = []
    for other, y in controls.items():
        for group, mask in ratios(info).items():
            if not mask.any():
                continue
            for key in [
                "joint",
                "complete",
                "partial",
                "words",
                "visible_joint",
                "withdrawn",
                "visible",
            ]:
                if not np.isfinite(x[key]).all():
                    continue
                d, q = paired(x[key], y[key], mask, idx)
                for i, k in enumerate((*CAPS[axis], "mean")):
                    result.append(
                        dict(
                            model=model,
                            rule=name,
                            axis=axis,
                            group=group,
                            base=other,
                            metric=key,
                            level=k,
                            n=int(mask.sum()),
                            delta=d[i],
                            lo=q[1, i],
                            hi=q[2, i],
                            adjusted_lo=q[0, i],
                            adjusted_hi=q[3, i],
                        )
                    )
    return result


def display(book, data, a, model, method, axis, info):
    start = time.perf_counter()
    if method.startswith("dep_"):
        dep = method.removeprefix("dep_")
        p, q = transitions(data["prob"], data["edge"], book.ptr, dep)
        use = {**data, "p": p, "q": q}
        name = MAIN
    else:
        use = data
        name = method
    views = many(book, use, name, axis)
    elapsed = time.perf_counter() - start
    per = details(book, a, data, info, views, axis, model not in ("lexical", "external"))
    return per, tables(model, method, axis, info, per, elapsed)


def choice(info, panels, options):
    mask = info["pos"]
    return min(
        options, key=lambda k: (-panels[k]["joint"][:, mask].mean(), panels[k]["words"].mean(), k)
    )


def process(stage, model, price=False):
    if stage not in ("dev", "test"):
        raise ValueError("use dev or test")
    book = read(stage)
    lock = DEST / (model + "-views.json")
    selectors = {}
    if stage == "test":
        selectors = json.loads(lock.read_bytes())
        if not (DEST / "grade.json").exists():
            raise ValueError("Freeze selections before the test")
    a = book.marks(release=stage == "test")
    info = stats(book, a)
    with np.load(outfile(model, stage)) as f:
        data = dict(f)
    idx = np.random.default_rng(83).multinomial(
        len(book), np.full(len(book), 1 / len(book)), size=5000
    )
    all_rows = []
    diffs = []
    for axis in CAPS:
        methods = [*DIRECT, *AUX, MAIN]
        if model == "shared":
            if price:
                methods.append("price")
            methods.extend("dep_" + k for k in ASSOCIATIONS[1:])
        panels = {}
        for name in methods:
            x, items = display(book, data, a, model, name, axis, info)
            panels[name] = x
            all_rows.extend(items)
            print(
                model,
                stage,
                name,
                axis,
                round(x["joint"][:, info["pos"]].mean(), 5),
                round(items[0]["make_s"], 3),
                flush=True,
            )
        if stage == "dev":
            selectors[axis] = {
                "direct": choice(info, panels, DIRECT),
                "single": choice(info, panels, ["mean_single", "independent_single"]),
                "law": choice(info, panels, [MAIN] + [k for k in methods if k.startswith("dep_")]),
            }
        ctrl = [
            "independent",
            selectors[axis]["direct"],
            selectors[axis]["single"],
            "chain_single",
            "mean",
            "peak",
        ]
        if stage == "test":
            diffs.extend(
                comparison(model, MAIN, axis, info, panels[MAIN], {k: panels[k] for k in ctrl}, idx)
            )
    if stage == "dev":
        lock.write_text(json.dumps(selectors, sort_keys=True, indent=2) + "\n")
    else:
        write(f"clause_view_{model}_{stage}_diff", diffs)
    write(f"clause_view_{model}_{stage}", all_rows)
    print("chosen", stage, model, selectors, flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:]:
        process(sys.argv[1], key, price=key == "shared")
