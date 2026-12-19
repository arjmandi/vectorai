"""One source quartet at one cap. Finish every independent write before issuing prompts."""

import argparse
import hashlib
import json
import resource
from time import perf_counter as clock

from counter_head import Individual
from modifier_wire import dictionary
from polarity_wire import marker
from public_worker import worker
from relation_assets import shared
from scope_bind import answers
from scope_fit import DIRECT, METHOD, RATES, writer
from scope_grade import evaluate, measure
from scope_questions import questions
from scope_sources import VERSIONS, prepare
from surface_fit import CACHE, ROOT
from surface_map import project
from surface_public import context, embeddings, nearest
from turn_trial import bytecheck
from turn_write import sq

from common import digest, save_json, verify

MODULES = (
    "angular_planes",
    "angular_wire",
    "counter_reader",
    "counter_head",
    "polarity_wire",
    "modifier_wire",
    "schedule_law",
    "cavity_law",
    "cavity_wire",
    "scope_bind",
    "scope_reader",
)


def names(scope, i, cap):
    key = f"{i:02}-{cap}"
    return ROOT / f"scope-{scope}" / (key + ".json"), CACHE / "scope-packets" / scope / key


def assets():
    data = shared()
    return (*data, dictionary(data[1])), Individual(data[0]), marker(data[1])


def encode(raw, models, cap, folder):
    start = clock()
    t = clock()
    h = context(models[0], embeddings(models[0])[raw])
    dt = clock() - t
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    for mode, (buf, item) in writer(h, models, cap).items():
        bytecheck(item, cap)
        if len(buf) != cap:
            raise ValueError("Wrong length")
        path = folder / mode
        path.write_bytes(buf)
        records[mode] = dict(sha256=digest(path), write=item)
    winner = min(DIRECT, key=lambda k: records[k]["write"]["loss"])
    return h, dict(
        encoded_s=dt,
        total_fit_s=clock() - start,
        target=hashlib.sha256(h.tobytes()).hexdigest(),
        energy=sq(h),
        center=sq(h - h.mean(0, dtype="f8")),
        selected=winner,
        outcomes=records,
    )


def teacher(doc, h, models, head, info, neg):
    m, tok, p, d, *_ = models
    qs = [a["question"] for a in doc.question_rows]
    t = clock()
    u, _, _ = project(h, m, p, d)
    ids = nearest(u, d)
    pos = answers(tok, ids, qs)
    qa = head.spans(tok, ids, qs)
    dt = clock() - t
    pred = dict(y=h, ids=ids, first=ids, positions=pos, model=qa)
    return dict(**evaluate(doc, tok, h, pred, info, neg), read_s=dt)


def trial(scope, i, cap, source, versions, shared_model, client, lock):
    from scope_check import validate

    models, head, neg = shared_model
    start = clock()
    tok = models[1]
    path, folder = names(scope, i, cap)
    states = {}
    sides = {}
    for v in VERSIONS:
        states[v], sides[v] = encode(versions[v], models, cap, folder / v)
        if scope == "dev":
            print(v, "written", round(clock() - start, 1), flush=True)
    questions_seen = None
    for v in VERSIONS:
        h = states[v]
        side = sides[v]
        doc = questions(tok, versions[v], source, v)
        qs = [r["question"] for r in doc.question_rows]
        if questions_seen is not None and qs != questions_seen:
            raise ValueError("Prompt changed")
        questions_seen = qs
        side["uid"] = doc.uid
        side["teacher"] = teacher(doc, h, models, head, source, neg)
        for key, row in side["outcomes"].items():
            buf = verify(folder / v / key, row["sha256"]).read_bytes()
            row.update(measure(doc, tok, h, source, neg, client, buf))
        if scope == "dev":
            for key in ("teacher", METHOD, side["selected"]):
                r = side["teacher"] if key == "teacher" else side["outcomes"][key]
                print(
                    v,
                    key,
                    r["correct"],
                    r["binding_verified"],
                    r["neural_verified"],
                    round(clock() - start, 1),
                    flush=True,
                )
    report = dict(
        lock=lock,
        scope=scope,
        i=i,
        group=source["group"],
        cap=cap,
        sides=sides,
        source_bytes=source["size"],
        elapsed_s=clock() - start,
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        teacher_peak_mlx=head.peak(),
    )
    validate(report, source, scope, i, cap, lock, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.part")
    save_json(temp, report)
    temp.replace(path)
    return report


def checked(path, source, scope, i, cap, pin, folder):
    from scope_check import validate

    row = json.loads(path.read_text())
    validate(row, source, scope, i, cap, pin, folder)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--i", type=int, default=0)
    parser.add_argument("--cap", type=int, choices=RATES, default=448)
    args = parser.parse_args()
    models = assets()
    docs, spec = prepare(models[0][1])
    i, cap = args.i, args.cap
    path, folder = names("dev", i, cap)
    if path.exists():
        checked(path, spec["dev"][i], "dev", i, cap, "development", folder)
        print("checked development", i, cap, flush=True)
        return
    with worker(MODULES, "scope_reader") as c:
        trial("dev", i, cap, spec["dev"][i], docs["dev"][i], models, c, "development")


if __name__ == "__main__":
    main()
