"""An explicitly exploratory indistinguishability check after aggregate grading."""

import hashlib
import json
from time import perf_counter as clock

import numpy as np
from window_basis import truth
from window_check import assets
from window_data import ROOT, index, material
from window_encode import CACHE, Encoder
from window_head import infer
from window_isolate import worker
from window_score import PACKETS, STORE
from window_wire import initial, parse_wire
from window_write import propose

from common import digest, save_json, verify
from interpreter import ROOMS, answer
from machine import attributes

IDX = 7
ROW = 3933
PREFIX = ROW + 1
QUESTION = "Is Daniel in the garden?"
FAMILIES = ("mean", "point", "stack", "deep", "ode")
DEST = CACHE / "alias"


def variants(data):
    src, off, _, qs = material(data, IDX, "original")
    assert src[ROW] == "Daniel moved to the garden."
    assert any(q.question == QUESTION and q.prefix == PREFIX and q.support == (ROW,) for q in qs)
    for room in ROOMS:
        doc = src.copy()
        doc[ROW] = doc[ROW].replace("garden", room)
        yield room, doc, off


def main():
    encoder = Encoder()
    data = index()
    h, p, nets, bank = assets()
    results = {}
    out = {}
    DEST.mkdir(exist_ok=True, parents=True)
    t = clock()
    with worker() as reader:
        for room, doc, off in variants(data):
            y = encoder(doc)
            gt = truth(doc)
            teacher = infer(y, h)[0]
            assert np.array_equal(gt, teacher)
            source = answer(attributes.typed(teacher), QUESTION, PREFIX)
            assert source == ("yes" if room == "garden" else "no", (ROW,))
            cases = out[room] = dict(
                target=doc[ROW],
                teacher=source.answer,
                teacher_rows=source.evidence,
                target_sha=hashlib.sha256(y.tobytes()).hexdigest(),
                methods={},
            )
            for k, blob, x in propose(y, off, h, p, nets, bank):
                m = x["method"]
                if m not in FAMILIES or not x["selected"]:
                    continue
                if room == "garden":
                    log = json.loads((STORE / f"{IDX:02}.json").read_text())["original"]
                    assert log["chosen"][m] == k and log["target"] == cases["target_sha"]
                    assert (
                        verify(
                            PACKETS / f"{IDX:02}" / "original" / k, log["results"][k]["sha256"]
                        ).read_bytes()
                        == blob
                    )
                _, profile, *_ = parse_wire(blob)
                filename = DEST / f"{room}-{m}.bin"
                filename.write_bytes(blob)
                sha = digest(filename)
                assert len(blob) == 2048
                if sha not in results:
                    packet = verify(filename, sha).read_bytes()
                    _, _, conf, _, _ = initial(packet, p)
                    f = attributes.typed(reader.request(packet)["fields"])
                    guess = answer(f, QUESTION, PREFIX)
                    results[sha] = dict(
                        method=m,
                        profile=profile,
                        confidence=float(conf[ROW]),
                        fact=list(f[ROW]),
                        answer=guess.answer,
                        evidence=guess.evidence,
                    )
                else:
                    ref = next(r for r in sorted(DEST.glob("*.bin")) if digest(r) == sha)
                    assert ref.read_bytes() == blob
                d = results[sha]
                cases["methods"][m] = dict(
                    sha256=sha,
                    correct=d["answer"] == source.answer,
                    verified=(
                        d["answer"] == source.answer
                        and d["evidence"] == source.evidence
                        and d["fact"] == list(attributes.typed(gt[ROW : ROW + 1])[0])
                    ),
                )
            print(
                room,
                cases["teacher"],
                {k: v["sha256"][:9] for k, v in cases["methods"].items()},
                round(clock() - t, 1),
                flush=True,
            )
    summary = {}
    for m in FAMILIES:
        groups = {}
        for d in out.values():
            a = d["methods"][m]
            groups.setdefault(a["sha256"], []).append(d["teacher"])
        summary[m] = dict(
            records=len(groups),
            forced_evidence=sum(len(a) - 1 for a in groups.values()),
            forced_answers=sum(min(a.count("yes"), a.count("no")) for a in groups.values()),
            correct=sum(t["methods"][m]["correct"] for t in out.values()),
            verified=sum(t["methods"][m]["verified"] for t in out.values()),
        )
    print(summary)
    save_json(
        ROOT / "window-alias.json",
        dict(
            source=IDX,
            row=ROW,
            prefix=PREFIX,
            question=QUESTION,
            summary=summary,
            variants=out,
            records=results,
        ),
    )


if __name__ == "__main__":
    main()
