"""Cross-fit numerical decisions on development. Refit without opening evaluation books."""

import json
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.poppy_learn import MODEL_SHAPE, fitting, forecast
from src.poppy_store import HOME, address
from src.poppy_value import (
    FOLDS,
    ORDER,
    ROUNDS,
    evaluate,
    filename,
    fit,
    folds,
    layout,
    training,
    transform,
)
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write

MODEL = HOME / "selectors.json"


def store(r, pred, fold, seconds):
    f = address(r["book"], "predictions")
    sha = save(f, dict(methods=np.array(ORDER), rounds=np.array(ROUNDS), predictions=pred))
    row = dict(
        split=r["split"],
        book=r["book"],
        input=r["sha"],
        nodes=int(r["nodes"]),
        fold=fold,
        methods=len(ORDER),
        fits=int(np.prod(MODEL_SHAPE)),
        seconds=seconds,
        bytes=f.stat().st_size,
        sha=sha,
    )
    check(np.array_equal(forecast(r, row), pred))
    return row


def main():
    check_seals("POPPY-LEARN-CODE")
    start = clock()
    rows, data = fitting()
    pred = [np.full((len(b.x), *MODEL_SHAPE), np.nan) for b in data]
    stats = []
    notes = []
    times = np.zeros(len(data))
    fields = data[0].fields
    mapping = layout(fields)
    learned = {}
    begin = clock()
    for part in range(FOLDS + 1):
        complete = part == FOLDS
        a, b = (
            (np.arange(len(data)), np.array([], dtype="i")) if complete else folds(len(data), part)
        )
        check(not set(a).intersection(b) and len(a) + len(b) == len(data))
        train = [data[j] for j in a]
        y, w = training(train)
        notes.append(
            dict(
                fold=part,
                books=len(train),
                queries=len(train) * 30,
                examples=len(w),
                total_weight=w.sum(),
                fitted="_".join(data[j].code for j in a),
                omitted="_".join(data[j].code for j in b),
            )
        )
        for h, key in enumerate(ORDER):
            step = clock()
            pieces = [transform(batch.x, fields, batch.sizes, key, mapping) for batch in data]
            x = np.vstack([pieces[t] for t in a])
            check(len(x) == len(y) and x.shape[1] == len(mapping[key]))
            cut = clock()
            for u in range(4):
                mark = clock()
                model = fit(x, y[:, u], w)
                end = clock()
                estimate = evaluate(model, x)
                loss = np.average((estimate - y[:, u, None]) ** 2, axis=0, weights=w)
                if complete:
                    learned[filename(key, u)] = model.model_to_string()
                for j in b:
                    t = clock()
                    v = evaluate(model, pieces[j])
                    check(np.isnan(pred[j][:, h, :, u // 2, u % 2]).all())
                    pred[j][:, h, :, u // 2, u % 2] = v
                    times[j] += clock() - t
                stats.append(
                    dict(
                        fold=part,
                        method=key,
                        target=filename(key, u),
                        rows=len(x),
                        cols=x.shape[1],
                        setup=cut - step if u == 0 else 0.0,
                        fit=end - mark,
                        other=clock() - end,
                        loss96=loss[0],
                        loss192=loss[1],
                    )
                )
                del model
            del pieces, x
            print(
                part, key, len(w), round(clock() - step, 3), round(clock() - start, 2), flush=True
            )
    check(len(learned) == len(ORDER) * 4 and len(stats) == len(learned) * (FOLDS + 1))
    pending = MODEL.with_suffix(".stage")
    pending.write_text(json.dumps(dict(fields=fields, models=learned), allow_nan=False))
    pending.replace(MODEL)
    record = [store(r, pred[j], j % FOLDS, times[j]) for j, r in enumerate(rows)]
    write("poppy_val_predictions", record)
    write("poppy_folds", notes)
    write("poppy_training", stats)
    write(
        "poppy_fit",
        [
            dict(
                models=len(learned),
                total=len(stats),
                setup=begin - start,
                total_seconds=clock() - start,
                bytes=MODEL.stat().st_size,
                sha=digest(MODEL),
            )
        ],
    )
    print("verified", len(learned), len(stats), len(rows), round(clock() - start, 2))


if __name__ == "__main__":
    main()
