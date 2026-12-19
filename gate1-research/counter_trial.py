"""Two records fully committed before the first prompt. One receipt per paired source."""

import hashlib
import json
import resource
from time import perf_counter as clock

from counter_data import split
from counter_head import bundle
from counter_pilot import SIDES, measure
from counter_reader import DIRECT
from counter_screen import RATES
from counter_write import writer
from drop_data import align
from public_worker import worker
from relation_assets import shared
from surface_fit import CACHE, ROOT
from surface_grade import decoded
from surface_map import project
from surface_public import context, embeddings, nearest
from turn_trial import bytecheck, compare
from turn_write import sq

from common import digest, save_json, verify

MODULES = ("angular_planes", "angular_wire", "counter_head", "counter_reader")


def names(scope, i, cap):
    label = f"{i:02}-{cap}"
    return ROOT / f"counter-{scope}" / (label + ".json"), CACHE / "counter-packets" / scope / label


def encode(raw, assets, cap, folder):
    m = assets[0]
    t = clock()
    h = context(m, embeddings(m)[raw.ids])
    elapsed = clock() - t
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    for mode, (w, info) in writer(h, assets, cap).items():
        bytecheck(info, cap)
        assert len(w) == cap
        dest = folder / mode
        dest.write_bytes(w)
        records[mode] = dict(sha256=digest(dest), write=info)
    picked = min(DIRECT, key=lambda k: records[k]["write"]["loss"])
    return h, dict(
        uid=raw.uid,
        source_bytes=len(raw.text.encode()),
        encoded_s=elapsed,
        target=hashlib.sha256(h.tobytes()).hexdigest(),
        energy=sq(h),
        center=sq(h - h.mean(0, dtype="f8")),
        selected=picked,
        outcomes=records,
    )


def teacher(doc, h, assets, prompts, positions):
    m, tok, p, d, _, _, _, head = assets
    t = clock()
    u, _, _ = project(h, m, p, d)
    ids = nearest(u, d)
    coords = head.spans(tok, ids, prompts)
    elapsed = clock() - t
    ref = compare(doc, tok, h, dict(ids=ids, positions=coords, first=ids, y=h))
    ref.update(read_s=elapsed, edits=[int(ids[j] == doc.ids[j]) for j in positions])
    return ref


def trace_case(doc, tok, ids, trace):
    for j, item in enumerate(trace):
        if item["verified"]:
            continue
        q = doc.question_rows[j]
        a, b = q["spans"][0]
        u, v = item["range"]
        return dict(
            qid=q["qid"],
            required=decoded(tok, doc.ids[a:b])[:18],
            read=decoded(tok, ids[a:b])[:18],
            expected=[a, b],
            predicted=decoded(tok, ids[u:v])[:48],
            interval=[u, v],
        )


def trial(scope, i, cap, source, pair, assets, client, pin):
    from counter_check import validate

    start = clock()
    path, folder = names(scope, i, cap)
    # Both calls have only one side, with a state-only interface to the writer.
    states = {}
    sides = {}
    for side, raw in zip(SIDES, pair, strict=True):
        states[side], sides[side] = encode(raw, assets, cap, folder / side)
    tok = assets[1]
    ids = None
    for side, raw in zip(SIDES, pair, strict=True):
        h = states[side]
        row = sides[side]
        doc = align(tok, raw)
        prompts = [q["question"] for q in doc.question_rows]
        qids = [q["qid"] for q in doc.question_rows]
        if ids is None:
            ids = (qids, prompts)
        assert ids == (qids, prompts)
        ref = teacher(doc, h, assets, prompts, source["positions"])
        row["teacher"] = ref
        for mode, item in row["outcomes"].items():
            w = verify(folder / side / mode, item["sha256"]).read_bytes()
            t = clock()
            pred = client.ask(w, prompts)
            item.update(measure(doc, tok, h, source, pred, ref, clock() - t))
            if len(pred["first"]):
                item["first_edits"] = [
                    int(pred["first"][j] == doc.ids[j]) for j in source["positions"]
                ]
            item["miss"] = trace_case(doc, tok, pred["ids"], item["trace"])
            if scope == "dev":
                print(i, cap, side, mode, item["top1"], item["verified"], flush=True)
    out = dict(
        scope=scope,
        i=i,
        group=source["group"],
        lock=pin,
        n=source["n"],
        cap=cap,
        questions=source["queries"],
        positions=source["positions"],
        targets=source["targets"],
        sides=sides,
        elapsed_s=clock() - start,
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        writer_peak_mlx=assets[-1].peak(),
    )
    validate(out, source, scope, i, cap, pin, folder)
    save_json(path, out)
    return out


def checked(path, source, scope, i, cap, pin, folder):
    from counter_check import validate

    row = json.loads(path.read_text())
    validate(row, source, scope, i, cap, pin, folder)
    return row


def main():
    assets = bundle(shared())
    docs, spec = split(assets[1])
    with worker(MODULES, "counter_reader") as client:
        for cap in RATES:
            trial(
                "dev", 0, cap, spec["dev"]["rows"][0], docs["dev"][0], assets, client, "development"
            )


if __name__ == "__main__":
    main()
