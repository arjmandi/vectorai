"""Independent measurement of selected records, asset union and numerical adequacy."""

import argparse
import hashlib
import json
from time import perf_counter as clock

import numpy as np
from common import OUTPUT, save_csv
from interpreter import answer

from . import assets, attributes, held, packet, profiles, reader, selection, tree, words, writer
from .data import independent


def bank(code):
    return assets.parameters(code, "reader")


def prefix(data):
    return tree.prefix(data) if data[:4] == tree.MAGIC else packet.prefix(data)


def numerical():
    held.sealed()
    head = np.load(assets.head())
    docs = independent()["test"]
    rows = []
    for i, (name, y, cap) in enumerate(selection.cases("test")):
        if i not in (0, 30, 60, 90):
            continue
        qs = docs[i].questions()
        for candidate in writer.library("ode"):
            model = bank(candidate.code)
            data = writer.generate(y, cap, candidate, profiles.NAMES[0])
            for which, wire in (("complete", data), ("prefix", prefix(data))):
                main = reader.restore_packet(wire, model)
                check = reader.restore_packet(wire, model, reference=True)
                for when, z, ref in zip(("mid", "end"), main, check, strict=True):
                    a, b = [attributes.typed(attributes.infer(x, head)[0]) for x in (z, ref)]
                    current = [answer(a, q.question, q.prefix) for q in qs]
                    reference = [answer(b, q.question, q.prefix) for q in qs]
                    rows.append(
                        dict(
                            input=name,
                            candidate=candidate.key,
                            packet=which,
                            depth=when,
                            relative=float(np.linalg.norm(z - ref) / np.linalg.norm(ref)),
                            maximum=float(np.abs(z - ref).max()),
                            sentences=len(a),
                            questions=len(qs),
                            changed_facts=sum(t != u for t, u in zip(a, b, strict=True)),
                            changed_answers=sum(
                                t.answer != u.answer
                                for t, u in zip(current, reference, strict=True)
                            ),
                            changed_trace_or_answer=sum(
                                t != u for t, u in zip(current, reference, strict=True)
                            ),
                        )
                    )
        print("checked", name, len(rows), flush=True)
    save_csv(OUTPUT / "machine-numerics.csv", rows)


def accounting():
    held.sealed()
    records = []
    for f in writer.FAMILIES:
        options = writer.library(f)
        library = {c.code for c in options}
        read_bytes = [assets.path(code, "reader").stat().st_size for code in sorted(library)]
        write_bytes = (
            [assets.path(code, "writer").stat().st_size for code in sorted(library)]
            if f != "tree"
            else [0] * len(library)
        )
        policy = selection.policy_path(f).stat().st_size
        observers = assets.head().stat().st_size + assets.word_head().stat().st_size
        profiles_size = profiles.FILE.stat().st_size
        records.append(
            dict(
                family=f,
                models=len(library),
                rates=2,
                one_reader=max(read_bytes),
                one_writer=max(write_bytes),
                observers=observers,
                profiles=profiles_size,
                policy=policy,
                all_readers=sum(read_bytes),
                all_writers=sum(write_bytes),
                reader_install=sum(read_bytes) + observers,
                total=sum(read_bytes) + sum(write_bytes) + observers + profiles_size + policy,
            )
        )
    save_csv(OUTPUT / "machine-costs.csv", records)


def format_batch(head, word, z, qs):
    fields, _ = attributes.infer(z, head)
    facts = attributes.typed(fields)
    decoded = words.decode(words.predict(z, word), word)
    payload = []
    for q in qs:
        r = answer(facts, q.question, q.prefix)
        if any(i < 0 or i >= q.prefix for i in r.evidence):
            raise ArithmeticError("Out-of-range predicted support")
        payload.append(
            dict(
                value=r.answer or None,
                locations=r.evidence,
                facts=[tuple(facts[j]) for j in r.evidence],
                wording=[decoded[j] for j in r.evidence],
            )
        )
    return json.dumps(payload, separators=(",", ":")).encode()


def benchmark():
    held.sealed()
    choice = selection.selected()
    docs = independent()["test"]
    models = {f: selection.policy(f) for f in writer.FAMILIES}
    head = np.load(assets.head())
    with np.load(assets.word_head()) as dat:
        word = dict(dat)
    for code in selection.codes():
        bank(code)
        if not code.startswith("tree"):
            assets.parameters(code, "writer")
    rng = np.random.default_rng(37595)
    rows = []
    for i, (name, h, cap) in enumerate(selection.cases("test")):
        qs = docs[i].questions()
        for j, key in enumerate(profiles.NAMES[:3]):
            for f in rng.permutation(writer.FAMILIES).tolist():
                options = writer.library(f)
                start = clock()
                x = attributes.features(h, cap, head)
                candidate = options[writer.choose(x, models[f], key)]
                selected = clock()
                wire = writer.generate(h, cap, candidate, key)
                written = clock()
                d = packet.BASE.unpack_from(wire)
                if wire[:4] == tree.MAGIC:
                    code = f"tree-{d[2]:02d}"
                else:
                    code = f"{packet.FAMILIES[d[2]]}-{d[3]:02d}"
                public = bank(code)
                _, z = reader.restore_packet(wire, public)
                solved = clock()
                payload = format_batch(head, word, z, qs)
                end = clock()
                first = prefix(wire)
                s0 = clock()
                _ = reader.restore_packet(first, public)
                s1 = clock()
                if f == "tree":
                    _ = reader.restore_packet(first, public)
                else:
                    _ = reader.restore_packet(wire, public, early_only=True)
                s2 = clock()
                assert (
                    d[4] == j
                    and candidate == options[choice[f][i, j, -1]]
                    and code == candidate.code
                )
                canonical = writer.generate(h, cap, candidate, profiles.NAMES[0])
                # The purpose changes the header and checksums. Compare the signed payload too.
                assert np.array_equal(z, reader.restore_packet(canonical, public)[1])
                assert (
                    wire[packet.BASE.size : len(first)] == canonical[packet.BASE.size : len(first)]
                    and wire[len(first) + 4 :] == canonical[len(first) + 4 :]
                )
                rows.append(
                    dict(
                        input=name,
                        use=key,
                        family=f,
                        candidate=candidate.key,
                        bytes=len(wire),
                        questions=len(qs),
                        reply_bytes=len(payload),
                        prefix_bytes=len(first),
                        selector_s=selected - start,
                        writer_s=written - selected,
                        state_s=solved - written,
                        format_batch_s=end - solved,
                        batch_s=end - start,
                        prefix_state_s=s1 - s0,
                        early_state_s=s2 - s1,
                        record_sha256=hashlib.sha256(canonical).hexdigest(),
                    )
                )
        if (i + 1) % 15 == 0:
            print("timed", i + 1, flush=True)
    save_csv(OUTPUT / "machine-timing.csv", rows)


def timings_report():
    import csv

    with held.TABLE.open(newline="") as stream:
        hashes = {(r["input"], r["candidate"]): r["sha256"] for r in csv.DictReader(stream)}
    with (OUTPUT / "machine-timing.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 135 * 3 * 3
    assert all(r["record_sha256"] == hashes[r["input"], r["candidate"]] for r in rows)
    out = []
    for goal in profiles.NAMES[:3]:
        for f in writer.FAMILIES:
            group = [r for r in rows if r["family"] == f and r["use"] == goal]
            assert len(group) == 135 and len(set(r["input"] for r in group)) == 135
            medians = {
                k[:-2] + "_median_ms": 1000 * np.median([float(r[k]) for r in group])
                for k in group[0]
                if k.endswith("_s")
            }
            totals = {
                k[:-2] + "_total_s": sum(float(r[k]) for r in group)
                for k in group[0]
                if k.endswith("_s")
            }
            out.append(
                dict(
                    use=goal,
                    family=f,
                    docs=len(group),
                    questions=sum(int(r["questions"]) for r in group),
                    **medians,
                    **totals,
                )
            )
    save_csv(OUTPUT / "machine-timing-summary.csv", out)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("step", choices=("benchmark", "report", "numerical"))
    args = q.parse_args()
    if args.step == "benchmark":
        accounting()
        benchmark()
    elif args.step == "numerical":
        numerical()
    else:
        timings_report()
