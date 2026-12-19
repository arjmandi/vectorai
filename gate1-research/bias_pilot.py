"""Separate early grouping and final readout bias on known development examples only."""

from time import perf_counter as clock

import numpy as np
from bias_model import soft_image
from pier_story import HERE, document
from qa_conditional import conditional
from qa_data import cohorts
from qa_encode import encode
from qa_flow import context, probability
from qa_head import norm
from qa_pilot import objects
from qa_wire import observe, vote

from common import save_json


def shortlist(h, reader, p, k=5):
    out = []
    x = observe(h, p)
    for j in range(0, len(h), 128):
        a = x[j : j + 128] @ reader.dict[999:].T
        subset = np.argpartition(-a, k - 1, axis=1)[:, :k]
        values = np.take_along_axis(a, subset, axis=1)
        order = np.argsort(-values, axis=1, kind="stable")
        out.append(999 + np.take_along_axis(subset, order, axis=1))
    return np.concatenate(out)


def compare(h, truth, reader, p, show=False):
    base = observe(h, p)
    labels = shortlist(h, reader, p)
    bank = reader.vec[labels]
    logits = (bank - p["center"]) / np.maximum(
        1e-8, np.linalg.norm(bank - p["center"], axis=2, keepdims=True)
    )
    records = {}

    def record(name, u):
        g = vote(u, p)
        nearest = np.concatenate(
            [(u[j : j + 192] @ reader.dict.T).argmax(1) for j in range(0, len(h), 192)]
        )
        right = ((p["groups"][g] == truth[:, None]) & p["valid"][g]).any(1)
        z = records[name] = dict(
            lex=int((nearest == truth).sum()),
            group=int(right.sum()),
            fixed=int(((nearest == truth) & (truth != labels[:, 0])).sum()),
            hurt=int(((nearest != truth) & (truth == labels[:, 0])).sum()),
        )
        if show:
            z.update(gone_in_cell=bool(right[215]), gone_is_top=bool(nearest[215] == truth[215]))
        return nearest

    record("base", base)
    for beta in (16.0, 32.0, 64.0):
        mid = soft_image(base, reader, beta)
        delta = norm(mid - p["center"]) - observe(context(reader.model, mid), p)
        for alpha in (0.25, 1.0):
            record(f"continuous_{beta:g}_{alpha:g}", norm(base + alpha * delta))

    # Diagnostic using local continuous mixtures of the top five. These are never serialized.
    mean = probability(32 * (logits * base[:, None, :]).sum(2))
    x0 = (mean[:, :, None] * bank).sum(1)
    t = conditional(reader.model.bert, x0, bank)
    err = ((t - h[:, None, :]) ** 2).sum(2)
    for tau in (1.0, 8.0):
        direction = norm((probability(-err / tau)[:, :, None] * logits).sum(1))
        record(f"conditional_{tau:g}", direction)
    return dict(n=len(h), listed=int((labels == truth[:, None]).any(1).sum()), variants=records)


def main():
    m, reader, p, tok = objects()
    docs = [("pier", document(tok, 0)), ("pier-edit", document(tok, 1))]
    docs.extend((str(i), d) for i, d in enumerate(cohorts(tok)["dev"]))
    report = {}
    for key, doc in docs:
        t = clock()
        h = encode(m, doc.ids)
        data = compare(h, doc.ids, reader, p, key.startswith("pier"))
        data["elapsed_s"] = clock() - t
        report[key] = data
        print(
            key,
            len(h),
            data["listed"],
            *(f"{v['lex']}/{v['group']}" for v in data["variants"].values()),
            round(data["elapsed_s"], 3),
            flush=True,
        )
        if key == "pier":
            print(
                [
                    (name, v["gone_is_top"], v["gone_in_cell"])
                    for name, v in data["variants"].items()
                ],
                flush=True,
            )
    save_json(HERE / "bias-pilot.json", report)


if __name__ == "__main__":
    main()
