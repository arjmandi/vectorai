"""Learn per-question probabilities on development books with out-of-book predictions."""

import gc
import sys
from collections import Counter
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from src.breadth import first
from src.edge_data import digest
from src.extent import Law
from src.flock_input import DIR, FLOOR, SEED, Material, audit_requests, redacted, saved
from src.reciprocal_grade import Labels
from src.reciprocal_view import logistic
from src.vertex_study import verify

from .common import write
from .hop_data import labels
from .reciprocal_display import saved as display
from .reciprocal_select import panel
from .rooted_data import files, tab
from .subjects_read import file as subjects
from .volume_data import gold


def audit():
    rows = []
    for b in range(16):
        t = labels(b)
        s = Counter(i for v in t["target"] for i in v)
        counts = [Counter(i for v in t["target"] if len(v) == h for i in v) for h in range(1, 5)]
        if list(map(len, t["target"])) != t["hops"] or any(
            sum(v.values()) != len(v) for v in counts
        ):
            raise ValueError("Check within-class occurrences")
        row = dict(
            book=b,
            questions=len(t["target"]),
            passages=len(s),
            marks=sum(s.values()),
            repeated=sum(c > 1 for c in s.values()),
            maximum=max(s.values()),
        )
        row.update({f"count{i + 1}": len(v) for i, v in enumerate(counts)})
        rows.append(row)
    if sum(r["repeated"] for r in rows) != 771 or sum(r["passages"] for r in rows) != 3186:
        raise ArithmeticError("Different training populations")
    write("flock_counts", rows)


def get(split):
    for k in ("FLOCK-PLAN", "FLOCK-FIT-CODE", "EXTENT-CODE", "SUBJECTS-" + split.upper()):
        verify(k + ".sha256")
    if split == "test":
        for tag in ("FLOCK-VAL", "RECIPROCAL-DISPLAY"):
            verify(tag + ".sha256")
        shows = {int(t["book"]): t["sha256"] for t in tab("reciprocal_display")}
    source = files(split)
    for (x, y), t in zip(panel(split), tab(f"subjects_{split}_read"), strict=True):
        b = x.book
        if b != int(t["book"]) or digest(subjects(b)) != t["sha256"]:
            raise ValueError("Changed individual reader")
        audit_requests(x.qs)
        with np.load(subjects(b)) as z, np.load(source[b][1]) as f:
            if not np.array_equal(f["faces_relative"], z["base0"]):
                raise ArithmeticError("Wrong scores")
            order = np.lexsort((f["ids"], -z["base0"]), axis=1)
            if not np.array_equal(np.take_along_axis(f["ids"], order, axis=1), x.ids):
                raise ArithmeticError("Wrong proposals")
            paid = np.take_along_axis(z["base64"], order, axis=1)
        item = Material.build(x, y, paid)
        if split == "test":
            earlier = display(b)
            if digest(earlier) != shows[b]:
                raise ValueError("Wrong earlier reading")
            with np.load(earlier) as z:
                ranks = np.lexsort((x.ids, -paid), axis=1)
                if not np.array_equal(z["incoming_rank"], item.address) or not np.array_equal(
                    z["paid_rank"], np.take_along_axis(x.ids, ranks, axis=1)
                ):
                    raise ArithmeticError("Unmatched single-question inputs")
        yield b, x, item


def development():
    s = {}
    for b, x, t in get("val"):
        a = Labels.from_edition(x, gold(b))
        rank = first(a.support, a.need, t.address)
        s[b] = (t, rank, a.mapped, (a.support[:, t.ids] != 0))
    return s


def fit(source, fold):
    selected = [v for b, v in source.items() if b % 4 != fold]
    p = redacted([v[0] for v in selected])
    rank = np.concatenate([v[1] for v in selected])
    ok = np.concatenate([v[2] for v in selected])
    law = Law(p.features[ok], rank[ok])
    n = sum(int(u.sum()) * len(t.ids) for t, _, u, _ in selected)
    design = np.empty((n, 43), dtype="f")
    response = np.empty(n, np.uint8)
    start = 0
    for t, _, u, w in selected:
        k = int(u.sum()) * len(t.ids)
        design[start : start + k] = t.design[u].reshape(-1, 43)
        response[start : start + k] = w[u].reshape(-1)
        start += k
    if start != n or np.min(response) != 0 or np.max(response) != 1:
        raise ValueError("Bad sample")
    model = CatBoostClassifier(
        iterations=192,
        depth=6,
        learning_rate=0.075,
        l2_leaf_reg=5,
        bootstrap_type="No",
        random_strength=0.0,
        border_count=48,
        loss_function="Logloss",
        random_seed=SEED,
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    ).fit(design, response)
    print("fit", fold, n, int(response.sum()), flush=True)
    return law, model, n, int(response.sum())


def emit(model, b, item, fold):
    law, fit, n, positive = model
    begin = perf_counter()
    rank = law.read(item.panel.features)
    logit = fit.predict(
        item.design.reshape(-1, 43), prediction_type="RawFormulaVal", thread_count=1
    ).reshape(item.design.shape[:2])
    prob = logistic(logit).clip(FLOOR, 1 - FLOOR)
    prior = item.design[:, :, 6]
    saved(b).parent.mkdir(exist_ok=True, parents=True)
    # The paid columns retain a separate sentinel for candidates absent from the old order.
    np.savez(
        saved(b),
        ids=item.ids,
        probability=prob,
        paid=prior,
        seen=item.design[:, :, 2] > 0,
        count=rank.frequency,
        incoming=item.address,
        score=item.score,
    )
    row = dict(
        fold=fold,
        book=b,
        n=len(logit),
        features=43,
        samples=n,
        positive=positive,
        locations=len(item.ids),
        cells=prob.size,
        mean=prob.sum(1).mean(),
        high=prob.max(),
        min=prob.min(),
        error=rank.error,
        seconds=perf_counter() - begin,
        sha256=digest(saved(b)),
    )
    print("read", b, round(row["mean"], 3), row["cells"], flush=True)
    return row


def main(split):
    if split not in ("val", "test"):
        raise ValueError("Wrong experiment")
    DIR.mkdir(exist_ok=True, parents=True)
    src = development()
    rows = []
    if split == "val":
        audit()
        for fold in range(4):
            model = fit(src, fold)
            for b, (item, *_) in src.items():
                if b % 4 == fold:
                    rows.append(emit(model, b, item, fold))
            del model
            gc.collect()
    else:
        verify("FLOCK-VAL.sha256")
        model = fit(src, -1)
        del src
        gc.collect()
        for b, _, item in get(split):
            rows.append(emit(model, b, item, -1))
    write("flock_" + split, sorted(rows, key=lambda a: a["book"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
