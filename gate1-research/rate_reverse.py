"""Intervene on one anomalous observed sign, outside the scored runs. No new writer."""

import argparse
import json
from hashlib import sha256

import numpy as np
from drop_data import align, split
from rate_signs import inputs, wire
from surface_fit import ROOT
from surface_grade import decoded
from turn_isolate import worker
from turn_planes import run
from turn_wire import finish, inspect, posterior, read, tag, values

from common import save_json


def order(buf, p, j, axis):
    f, b = inspect(buf)
    original = read(buf, p)
    lev = original["level"]
    q = values(p, original["g"], lev, original["gain"])
    bits = np.unpackbits(np.frombuffer(b[f[9] :], "u1"), bitorder="little")[: f[10]]
    if not original["signs"][j, axis]:
        raise ValueError("Selected sign missing")
    lo, hi = 0, len(bits)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        signs, _ = run(q, lev, mid, bits=bits[:mid])
        if signs[j, axis]:
            hi = mid
        else:
            lo = mid
    flip = bits.copy()
    flip[lo] ^= 1
    w = finish(f, b[: f[9]] + np.packbits(flip, bitorder="little").tobytes())
    after = read(w, p)
    diff = np.argwhere(original["signs"] != after["signs"])
    if diff.tolist() != [[j, axis]]:
        raise ValueError("Sign changed later adaptive measurements")
    xor = sum((a ^ b).bit_count() for a, b in zip(buf[32:], w[32:], strict=True))
    if xor != 1:
        raise ValueError("Unexpected change to body")
    return w, dict(
        index=lo,
        byte=32 + f[9] + lo // 8,
        lsb=lo % 8,
        sign=int(original["signs"][j, axis]),
        before=sha256(buf).hexdigest(),
        after=sha256(w).hexdigest(),
        other_measurements=len(diff) - 1,
    )


def effect(buf, p, tok, j):
    packet = read(buf, p)
    if np.count_nonzero(packet["g"] == packet["g"][j]) != 1:
        raise ValueError("Test requires a singleton region")

    def score(mode):
        q, _ = posterior(packet, p, mode)
        return q[j]

    q = score("field")
    np.testing.assert_array_equal(q, score("row"))
    idx = p["groups"][packet["g"][j]]
    return [
        dict(word=decoded(tok, np.array([int(idx[k])])), mass=float(q[k]))
        for k in q.argsort()[::-1][:2]
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    prior = json.loads((ROOT / "rates-hester.json").read_text())
    tok, p = inputs()
    i, j = prior["i"], prior["j"]
    signs = [{s["axis"] for s in row["measured"]} for row in prior["rows"][-2:]]
    (axis,) = signs[1] - signs[0]
    before = wire(i, 13, "field")
    repaired, event = order(before, p, j, axis)
    report = dict(
        i=i,
        j=j,
        axis=axis,
        event=event,
        before=effect(before, p, tok, j),
        after=effect(repaired, p, tok, j),
    )
    print(report, flush=True)
    if not args.full:
        save_json(ROOT / "rates-one-sign.json", report)
        return
    example = json.loads((ROOT / "turn-held-13-examples.json").read_text())["cases"]["direct"]
    doc = align(tok, split(tok)[0]["held"][i])
    qs = [r["question"] for r in doc.question_rows]
    q = example["j"]
    a, b = example["positions"][0]
    cases = []
    with worker() as client:
        for label, buf in (("original", before), ("reversed", repaired)):
            for mode in ("field", "row"):
                packet = tag(buf, mode, True)
                out = client.ask(packet, qs)
                s, t = map(int, out["positions"][q])
                y = out["ids"]
                cases.append(
                    dict(
                        label=label,
                        mode=mode,
                        charge=len(packet),
                        sha256=sha256(packet).hexdigest(),
                        first=decoded(tok, out["first"][a:b]),
                        reference=decoded(tok, y[a:b]),
                        answer=decoded(tok, y[s:t]),
                        range=[s, t],
                        errors=int(np.count_nonzero(y != doc.ids)),
                        retained=bool(np.array_equal(y[a:b], doc.ids[a:b])),
                        verified=bool((a, b) == (s, t) and np.array_equal(y[a:b], doc.ids[a:b])),
                        read_s=float(out["read_s"]),
                        peak=int(out["peak"]),
                    )
                )
    if (
        cases[0]["sha256"] != example["field"]["sha256"]
        or cases[0]["answer"] != example["field"]["response"]
    ):
        raise ValueError("Original result not reconstructed")
    print(cases, flush=True)
    save_json(
        ROOT / "rates-one-sign-full.json", dict(**report, cases=cases, question=example["qid"])
    )


if __name__ == "__main__":
    main()
