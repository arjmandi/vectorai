"""Fixed new collections. Isolate all readers and keep the original factor outcomes."""

import hashlib
import json
from contextlib import ExitStack

import numpy as np
from exchange import improve
from factor_lab import CAP, ROOT, clock, fc, heads, isolated, persist, write_factor
from held import check
from scene_codec import encode
from style import PRIOR, read_prior
from train_scene import extract

from common import save_json, verify
from hidden import PROJECTION, contextual
from innovation_data import items
from machine import observations, words
from phase_data import Fixture
from phase_score import compare, observe, oracle

INDICES = tuple(range(160, 176))
ORDERS = ("original", "edited", "shuffled", "mixed")
ROOT_DATA = ROOT / "exchange"
PACKETS = ROOT / "tmp" / "exchange"


def documents(i):
    raw = {x.order: x for x in items(i) if x.order in ("structured", "edit42")}
    seq = np.arange(420)
    perm = np.random.default_rng(66123 + i).permutation(420)
    for name in ORDERS:
        d = raw["structured" if name in ("original", "shuffled") else "edit42"]
        order = seq if name in ("original", "edited") else perm
        yield Fixture(i, name, 420, [d.parts[j] for j in order], d.edits[order])


def packets(y, head, w, model):
    for family in ("linear", "direct", "ode"):
        t = clock()
        wire, meta = write_factor(y, head, w, family)
        fit = clock() - t
        yield "before_" + family, wire, meta, t
        t = clock()
        repaired, info = improve(y, head, wire)
        yield (
            "after_" + family,
            repaired,
            {**meta, "initial_loss": meta["loss"], "repair": info},
            t - fit,
        )
    t = clock()
    product, stats = encode(*extract(y, head, model), CAP)
    yield "product", product, stats, t


def grade(d, y, head, w, model, clients, cache):
    out = {}
    truth = observations.prepare(d, w)

    def score(key, r, entry):
        stats, pred = observe(r, truth)
        for k, a, _b, _c, exact in observations.suffixes(truth, r["slots"]):
            stats[f"span{k}"] = int(np.sum(exact & pred.verified & (a == k)))
        bad = np.flatnonzero((r["slots"] != truth.slots).any(1))
        if len(bad):
            stats["word_failure"] = [d.sentences()[bad[0]], words.decode(r["slots"][bad[:1]], w)[0]]
        wrong = np.flatnonzero(~pred.verified)
        if len(wrong):
            j = wrong[0]
            q = truth.questions[j]
            stats["fact_failure"] = [
                q.question,
                q.answer,
                str(pred.values[j]),
                [d.sentences()[j] for j in q.support],
            ]
        if d.order in ("original", "shuffled"):
            cache[key] = pred
        else:
            mask = np.repeat(d.edits, 6)
            stats["pairs"] = compare(cache[key], pred, mask)
            stats["unchanged"] = compare(cache[key], pred, ~mask)
        out[key] = dict(
            **entry,
            **stats,
            read_s=float(r["read_s"]),
            reader_peak=int(r.get("reader_peak", 0)),
            solve_s=float(r["solve_s"]),
            sse=float(np.sum((y - r["z"]) ** 2)),
            energy=float(np.sum(y**2)),
        )

    score("teacher", oracle(y, head, w), {})
    for key, wire, meta, t in packets(y, head, w, model):
        dest = PACKETS / d.key / key
        entry = persist(dest, wire, meta, t)
        reader = clients["product" if key == "product" else "factor"]
        blob = verify(dest, entry["sha256"]).read_bytes()
        assert len(blob) == CAP and not any(blob[CAP - entry["padding"] :])
        r = reader.request(blob)
        score(key, r, entry)
        if key == "after_ode":
            ref = fc.solve(blob, reference=True)
            out[key]["audit"] = check(ref, r, truth, head, w)
    return out


def main():
    ROOT_DATA.mkdir(exist_ok=True, parents=True)
    head, w = heads()
    model = read_prior()
    vocab = sorted({s for i in INDICES for d in documents(i) for s in d.sentences()})
    sha = json.loads(open("results/shared.json").read())[PROJECTION.name]["sha256"]
    start = clock()
    with np.load(verify(PROJECTION, sha)) as projection:
        z = (contextual(vocab) - projection["center"]) @ projection["basis"]
    lookup = dict(zip(vocab, z, strict=True))
    info = ROOT / "exchange-inputs.json"
    if not info.exists():
        save_json(
            info,
            dict(distinct=len(vocab), encoder_s=clock() - start, indices=INDICES, projection=sha),
        )
    with ExitStack() as stack:
        clients = dict(
            product=stack.enter_context(isolated("scene_codec", PRIOR)),
            factor=stack.enter_context(isolated("factor_code")),
        )
        for i in INDICES:
            dest = ROOT_DATA / f"{i}.json"
            if dest.exists():
                continue
            data = {}
            cache = {}
            for d in documents(i):
                y = np.stack([lookup[s] for s in d.sentences()])
                outcomes = grade(d, y, head, w, model, clients, cache)
                if d.order in ("edited", "mixed"):
                    assert outcomes["teacher"]["pairs"]["changed"] == 252
                data[d.order] = dict(
                    outcomes=outcomes,
                    target_sha=hashlib.sha256(y.tobytes()).hexdigest(),
                    sentence_sha=hashlib.sha256("\n".join(d.sentences()).encode()).hexdigest(),
                )
            save_json(dest, data)
            m = data["mixed"]["outcomes"]
            print(
                i,
                round(clock() - start, 1),
                [m[t]["strict"] for t in ("before_ode", "after_ode", "after_direct", "product")],
                flush=True,
            )


if __name__ == "__main__":
    main()
