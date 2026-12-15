"""Training-only error analysis for article selection and sentence identification."""

import sys
from itertools import batched
from time import perf_counter

import numpy as np
import orjson
import pandas as pd

from src.two_sentences import conditional, metric, replies
from src.two_titles import Network
from src.twowiki import HOME

from .two_titles import get, predict, tasks


def ranks(net, raw, count):
    order = np.argsort(-raw, kind="stable")
    k = 4 if count > 0 else 2
    return dict(graph=net.basic(k), individual=order[:k], threshold=np.flatnonzero(raw > 0))


def run(tag, use="fit"):
    start = perf_counter()
    c = get("count-" + use)
    model = get("title-" + use)
    sent = get("sent-" + use) if tag == "all" else None
    data = []
    errors = []
    for group in batched(tasks("probe"), 128):
        nets = [Network(q) for q, _ in group]
        count = predict(c, [np.vstack([v.count_features() for v in nets])])[0]
        scores = predict(model, [v.features() for v in nets])
        guesses = [ranks(v, r, a) for v, r, a in zip(nets, scores, count, strict=True)]
        if sent:
            tmp = [conditional(v, z["individual"]) for v, z in zip(nets, guesses, strict=True)]
            result = predict(sent, [t[0].astype("f2").astype("f") for t in tmp])
        for h, ((q, truth), v, raw, y, choice) in enumerate(
            zip(group, nets, scores, count, guesses, strict=True)
        ):
            names = {t for t, _ in truth}
            predicted = v.nameset(choice["individual"])
            row = dict(
                n=1,
                count=int((4 if y > 0 else 2) == len(names)),
                count4=int(len(names) == 4),
                appears=int(names.issubset(v.names)),
                **{k: int(v.nameset(idx) == names) for k, idx in choice.items()},
            )
            if names != predicted:
                errors.append(
                    dict(
                        q=q.question,
                        case="doc",
                        missing=sorted(names - predicted),
                        extra=sorted(predicted - names),
                        count=round(y, 3),
                        scores={v.names[j]: round(raw[j], 3) for j in np.argsort(-raw)[:6]},
                        named=[v.names[j] for j in np.flatnonzero(v.explicit)],
                    )
                )
            if sent:
                addr = tmp[h][1]
                for i, spare in enumerate([-3, -1, 0, 1, 2, 3, 5, 50]):
                    sel = replies(addr, result[h], spare)
                    em, f1, _, _ = metric(sel, truth)
                    row["em" + str(i)] = em
                    row["f" + str(i)] = f1
                if row["individual"] and not row["em2"]:
                    sel = replies(addr, result[h])
                    errors.append(
                        dict(
                            q=q.question,
                            case="sentence",
                            missing=sorted(truth - sel),
                            extra=sorted(sel - truth),
                            truth=sorted(truth),
                            scores=[
                                (a, round(s, 3))
                                for a, s in zip(addr, result[h], strict=True)
                                if a in truth or a in sel
                            ],
                        )
                    )
            data.append(row)
    path = HOME / f"errors-{tag}-{use}.json"
    path.write_bytes(orjson.dumps(errors, option=orjson.OPT_SERIALIZE_NUMPY))
    frame = pd.DataFrame(data)
    print(tag, len(frame), round(perf_counter() - start, 3), flush=True)
    print(frame.mean().round(5).to_string())
    print(frame.groupby("count4").mean().T.round(5).to_string())


if __name__ == "__main__":
    run(*sys.argv[1:])
