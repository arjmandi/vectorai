"""A common text-in, evidence-out path for the packed public and local encoders."""

import json

import numpy as np
from scipy.special import expit, logit

from .nonempty_features import describe
from .nonempty_fit import score
from .nonempty_reader import cast
from .opinion_law import blend
from .show_evidence import CAPS, add_best, optimize


def additive(book, credit):
    caps = CAPS["word"]
    mask = np.empty((len(caps), *credit.shape), bool)
    if (
        credit.shape != (book.ptr[-1], len(book.keys))
        or not np.isfinite(credit).all()
        or credit.min() < 0
    ):
        raise ValueError("Invalid evidence inputs")
    for r in book.rows:
        c = book.words[r]
        for j in range(len(book.keys)):

            def pick(limit, lock, c=c, u=credit[r, j]):
                return add_best(u, c, limit, lock)[1]

            mask[:, r, j] = optimize(pick, caps, len(c), "chain_reverse")
    return mask


def payload(book, score, polarity, tau, z):
    selected = score >= tau
    if not np.all((polarity == 1) | (polarity == 2)):
        raise ValueError("Invalid reported polarity")
    if not np.all(z[1:] >= z[:-1]):
        raise ValueError("Non-nested response")
    data = []
    for i, r in enumerate(book.rows):
        spans = book.spans[r]
        for j, key in enumerate(book.keys):
            hit = selected[r, j]
            words = polarity[r, j]
            # Each quoted string is serialized once. The levels reference the same local IDs.
            source = [[int(k), spans[k], int(words[k])] for k in np.flatnonzero(hit | z[-1, r, j])]
            data.append(
                [
                    book.identifiers[i],
                    key,
                    source,
                    np.flatnonzero(hit).tolist(),
                    [np.flatnonzero(visible).tolist() for visible in z[:, r, j]],
                ]
            )
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode()


def small(book, raw, calibrated, name, plan, spec):
    if name in ("early", "shared", "lexical"):
        x = calibrated[name]
        output = x["prob"]
        positive = x["positive"]
    elif name == "first":
        x = blend(book, calibrated["shared"], calibrated["lexical"], **plan)
        output = x["prob"]
        positive = x["positive"]
    else:

        def mixed(key):
            left, right = calibrated.values()
            a = plan["alpha"]
            return expit((1 - a) * logit(left[key]) + a * logit(right[key]))

        f = describe(book, raw)
        s, e = score(f, spec["parameters"])
        x = cast(book, f, s, e, spec["name"], {})
        output = x["score"] * np.repeat(mixed("mentioned"), np.diff(book.ptr), axis=0)
        positive = mixed("positive")
    tag = np.repeat(np.where(positive >= 0.5, 1, 2), np.diff(book.ptr), axis=0)
    return output, tag


def packed(net, book, docs, width):
    from laya_evidence.packing import prepare_document

    q = list(book.claims)
    prep = [prepare_document(net.tok, d["text"], d["spans"], q, net.input_cfg) for d in docs]
    result = net.engine.score(prep, max_claims_per_pass=width)
    scores = np.concatenate([x.probs.transpose(1, 0, 2) for x in result])
    total = scores[:, :, 1] + scores[:, :, 2]
    polarity = np.where(scores[:, :, 1] >= scores[:, :, 2], 1, 2)
    work = {
        k: sum(r.usage[k] for r in result) for k in ("passes", "input_tokens", "groups", "windows")
    }
    return total, polarity, work
