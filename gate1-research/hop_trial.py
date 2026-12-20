"""One source-rate pair. The record and selection are fixed before any QA invocation."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from hop_choice import ARMS, DIRECT, cap, writer
from hop_extended import check_nested, enlarged, measure
from hop_grade import prompts, support
from hop_prompts import respond
from modifier_wire import dictionary
from relation_assets import shared
from string_wire import KEYS, SETTINGS, flat
from surface_fit import CACHE, ROOT
from surface_map import project
from surface_public import context, embeddings, nearest, spans
from text_constraint import alphabet
from turn_trial import bytecheck
from turn_write import sq

from common import digest, save_json, verify


def models():
    bank = shared()
    bank[0].requires_grad_(False)
    return (*bank, dictionary(bank[1]), alphabet(bank[1]))


def paths(split, rate, i):
    key = f"{i:04}-{rate}"
    return ROOT / f"hop-{split}" / (key + ".json"), CACHE / "hop-packets" / split / key


def ceiling(h, raw, doc, assets):
    m, tok, p, d, *_ = assets
    qs = prompts(doc)
    t = clock()
    head, _, _ = project(h, m, p, d)
    est = nearest(head, d)
    positions = respond(tok, est, qs, lambda *a: spans(m, *a))
    dt = clock() - t
    truth = support(tok, raw, doc)
    observed = enlarged(tok, raw, est, positions, truth)
    begin = clock()
    if np.array_equal(est, raw):
        direct = observed.copy()
        repeat = False
    else:
        pos = respond(tok, raw, qs, lambda *a: spans(m, *a))
        direct = enlarged(tok, raw, raw, pos, truth)
        repeat = True
    return dict(**observed, sse=0.0, read_s=dt), dict(
        **direct, sse=0.0, recomputed=repeat, extra_s=clock() - begin
    )


def check_score(x, source):
    check_nested(x)
    if (
        not 0 <= x["correct"] <= source["n"]
        or x["pieces"] != source["n"]
        or x["n_steps"] != source["steps"]
        or x["sse"] < 0
        or not np.isfinite(x["sse"])
    ):
        raise ValueError("Invalid score")
    rows = x["trace"]
    if len(rows) != 1 + source["steps"]:
        raise ValueError("Incomplete question chain")
    for item in rows:
        a, b = item["a"], item["b"]
        if (a, b) != (-1, -1) and not 0 <= a < b <= x["pieces"]:
            raise ValueError("Response outside source")
        binary = (
            "verified",
            "located",
            "evidence",
            "exact",
            "possible",
            "in_paragraph",
            "normalized",
            "whole",
        )
        if any(item[k] not in (0, 1) for k in binary) or not 0 <= item["token_f1"] <= 1:
            raise ValueError("Invalid answer statistic")
        if item["verified"] and not all(
            item[k] for k in ("located", "evidence", "in_paragraph", "exact", "possible")
        ):
            raise ValueError("Unsupported score")
    for key, expected in [
        ("original", rows[0]["verified"]),
        ("last", rows[-1]["verified"]),
        ("steps", sum(y["verified"] for y in rows[1:])),
        ("supports", sum(y["evidence"] for y in rows[1:])),
        ("chain", int(all(y["verified"] for y in rows[1:]))),
        ("whole_chain", int(all(y["whole"] for y in rows[1:]))),
        ("all_supports", int(all(y["evidence"] for y in rows[1:]))),
        ("possible", sum(y["possible"] for y in rows[1:])),
    ]:
        if x[key] != expected:
            raise ValueError("Inconsistent totals")


def receipt(row):
    # Include scores and all write choices. Detect accidental changes to archived tables.
    obj = {k: v for k, v in row.items() if k != "receipt"}
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def verify_item(row, source, split, rate, pin, folder):
    size = cap(source["n"], rate)
    if (
        row["source"] != source
        or row["cap"] != size
        or row["rate"] != rate
        or row["split"] != split
        or row["pin"] != pin
    ):
        raise ValueError("Item changed")
    for k in ("teacher", "wording"):
        check_score(row[k], source)
    if row["wording"]["correct"] != source["n"]:
        raise ValueError("Wrong reference")
    out = row["outcomes"]
    if set(out) != set(ARMS):
        raise ValueError("Missing or surplus outcome")
    for k, x in out.items():
        check_score(x, source)
        info = x["write"]
        cost = info["rate"]
        if (
            cost["header"] != 32
            or cost["padding"] < 0
            or any(cost.get(a, 0) < 0 for a in ("body", "regions", "signs", "rounding"))
        ):
            raise ValueError("Invalid byte counts")
        used = sum(cost.get(a, 0) for a in ("body", "regions", "header", "padding"))
        if 8 * (size - used) != cost.get("signs", 0) + cost.get("rounding", 0):
            raise ValueError("Budget discrepancy")
        if k not in KEYS and (
            info["setting"] != "static"
            or len(info["options"]) != 1
            or 8 * cost["body"] != cost["quantized_bits"] + cost["fill_bits"]
        ):
            raise ValueError("Incorrect state layout")
        if not np.isfinite(info["options"]).all() or min(info["options"]) < 0:
            raise ValueError("Invalid writer score")
        bytecheck(info, size)
        if not np.isclose(info["sse"], x["sse"], rtol=1.0e-6, atol=1.0e-7) or info["sse"] != min(
            info["options"]
        ):
            raise ValueError("Selected candidate did not replay")
        if k in KEYS:
            if (
                len(info["options"]) != len(SETTINGS)
                or info["setting"] != SETTINGS[int(np.argmin(info["options"]))]
            ):
                raise ValueError("Incorrect conditional fit")
        if folder is not None:
            b = verify(folder / k, x["sha256"]).read_bytes()
            if len(b) != size:
                raise ValueError("Wrong packet length")
            if k in KEYS and flat(b)[:2] != (k, info["setting"]):
                raise ValueError("Incorrect header")
    if row["selected"] != min(DIRECT, key=lambda k: out[k]["write"]["sse"]):
        raise ValueError("Direct selector mismatch")
    if row["receipt"] != receipt(row):
        raise ValueError("Changed receipt")


def trial(source, raw, doc, split, rate, assets, client, pin):
    m, tok, *_ = assets
    path, folder = paths(split, rate, source["i"])
    if path.exists():
        obj = json.loads(path.read_text())
        verify_item(obj, source, split, rate, pin, folder)
        return None
    t0 = clock()
    size = cap(len(raw), rate)
    t = clock()
    h = context(m, embeddings(m)[raw])
    dt = clock() - t
    records, chosen, history = writer(h, assets, size)
    folder.mkdir(exist_ok=True, parents=True)
    table = {}
    for k, (b, w) in records.items():
        bytecheck(w, size)
        fp = folder / k
        fp.write_bytes(b)
        table[k] = dict(sha256=digest(fp), write=w)
    fixed = clock() - t0
    teacher, wording = ceiling(h, raw, doc, assets)
    for k in ARMS:
        b = verify(folder / k, table[k]["sha256"]).read_bytes()
        table[k].update(measure(h, raw, doc, tok, b, client))
    item = dict(
        source=source,
        rate=rate,
        split=split,
        cap=size,
        pin=pin,
        teacher=teacher,
        wording=wording,
        selected=chosen,
        outcomes=table,
        encoder_s=dt,
        all_writes_s=fixed,
        target=hashlib.sha256(h.tobytes()).hexdigest(),
        energy=sq(h),
        center=sq(h - h.mean(0, dtype="f8")),
        inverse=history,
        total_s=clock() - t0,
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    item["receipt"] = receipt(item)
    verify_item(item, source, split, rate, pin, folder)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".json.part")
    save_json(tmp, item)
    tmp.replace(path)
    return item
