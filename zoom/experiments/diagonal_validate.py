"""Complete legal-score and address parity, with recoverable label-free blocks."""

import csv
import json
import sys
from pathlib import Path
from time import perf_counter as clock

import torch

from src.data import RESULTS
from src.diagonal import Strip
from src.diagonal_quotes import PANEL, offsets
from src.edge_data import digest
from src.enumeration import DIR, records
from src.enumeration_addresses import Surface, save
from src.enumeration_addresses import load as reload

from .common import write
from .diagonal_modes import DECISIONS, HeadCall, frozen
from .diagonal_pilot import compare, pick
from .diagonal_reader import CONFIGS, load, prepare
from .enumeration_fetch import verify
from .enumeration_fit import hash_order
from .enumeration_reference import tokenizer

N = 16
ROLES = ("dense", "direct", "factor")


def methods(key, selected):
    return {"dense": "dense", **selected[key]}


def name(config, role, level):
    base = config + ("" if role == "dense" else "_" + role)
    return base + ("" if level == "center" else "_" + level)


def views(x, r, fn, result):
    pairs = {}
    locations = {}
    for key, price in PANEL:
        pairs[key] = tuple(map(tuple, fn.decode(result[2], result[3] + price, r.n)))
        locations[key] = offsets(x.text, pairs[key], r.offsets)
    if not set(pairs["strict"]) <= set(pairs["center"]) <= set(pairs["wide"]):
        raise ArithmeticError("Non-nested pairs")
    return pairs, locations


def row(k, x, r, config, cls, ctx, modes):
    gap, pad = CONFIGS[config]
    size = r.length if pad else r.n
    band = Strip(r.n, size, gap)
    ref = modes["dense"](cls, ctx, size)
    truth, quotes = views(x, r, modes["dense"], ref)
    rows = []
    answers = {}
    for role, fn in modes.items():
        z = ref if role == "dense" else fn(cls, ctx, size)
        match = compare(ref, fn.complete(z), band)
        for key in ("changed", "different", "quotes"):
            match.pop(key)
        pairs, reply = (truth, quotes) if role == "dense" else views(x, r, fn, z)
        for level, edges in reply.items():
            output = x.names(edges)
            answers[name(config, role, level)] = edges
            other = x.names(quotes[level])
            rows.append(
                dict(
                    case=k,
                    config=config,
                    role=role,
                    method=fn.method,
                    level=level,
                    input=r.length,
                    n=r.n,
                    size=size,
                    clipped=int(r.clipped),
                    square=size * size,
                    legal=len(band.addresses[0]),
                    strip=band.n * band.w,
                    threshold=ref[-1].item(),
                    **match,
                    pairs=len(pairs[level]),
                    locations=len(edges),
                    blank=sum(a == b for a, b in edges),
                    normalized=len(output),
                    changed=int(pairs[level] != truth[level]),
                    diff=len(set(truth[level]) ^ set(pairs[level])),
                    address=int(edges != quotes[level]),
                    answer=int(output.keys() != other.keys()),
                )
            )
    return rows, answers


def sign(data):
    files = [
        DECISIONS,
        Path(__file__),
        Path(__file__).parents[1] / "src/diagonal_quotes.py",
        Path(__file__).with_name("diagonal_modes.py"),
    ]
    return dict(order=hash_order(data), files=[digest(path) for path in files])


def check(sub, selection):
    record = sub / "stamp.json"
    if not record.is_file():
        return False
    expected = json.loads(record.read_text())
    for name in ("rows.csv", "replies.npz"):
        if expected[name] != digest(sub / name):
            raise OSError("Truncated checkpoint")
    if expected["selection"] != selection:
        raise OSError("Changed code or data")
    return True


def store(sub, selection, rows, out):
    sub.mkdir(parents=True, exist_ok=True)
    save(sub / "replies.npz", out, selection["order"])
    with (sub / "rows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    state = {name: digest(sub / name) for name in ("replies.npz", "rows.csv")}
    state["selection"] = selection
    tmp = sub / "stamp.stage"
    tmp.write_text(json.dumps(state))
    tmp.replace(sub / "stamp.json")


def evaluate(chunk, start, tok, models):
    batch = []
    bank = {}
    for k, item in enumerate(chunk, start):
        r = prepare(tok, item.x)
        x = Surface.from_request(item.x)
        cls, ctx = r.encoder(models["paper"]["dense"].cls)
        for key in CONFIGS:
            rows, out = row(k, x, r, key, cls, ctx, models[key])
            batch.extend(rows)
            for label, edges in out.items():
                bank.setdefault(label, []).append(edges)
    return batch, bank


@torch.inference_mode()
def run(pilot=False):
    torch.set_num_threads(1)
    verify("MultiSpanQA_expand_data.zip")
    tok = tokenizer()
    modes = (
        {key: dict(direct="thin_window", factor="thin_factor") for key in CONFIGS}
        if pilot
        else frozen()
    )
    models = {}
    for key in CONFIGS:
        model = load(key)
        if key == "card":
            # Same immutable encoder tensors and exact same tokenization.
            model.token_representation = models["paper"]["dense"].cls.token_representation
        models[key] = {k: HeadCall(model, key, v) for k, v in methods(key, modes).items()}
    if pilot:
        from src.enumeration import Example

        data = [Example(str(i), x, ()) for i, x in pick("pilot", tok)]
        rows, _ = evaluate(data, 0, tok, models)
        write("diagonal_validate_pilot", rows)
        print("pilot", len(rows), max(z["final"] for z in rows), sum(z["address"] for z in rows))
        return
    data = list(records("valid", labeled=False))
    root = DIR / "validation"
    rows = []
    book = {}
    t = clock()
    for start in range(0, len(data), N):
        batch = data[start : start + N]
        stamp = sign(batch)
        folder = root / str(start)
        if not check(folder, stamp):
            store(folder, stamp, *evaluate(batch, start, tok, models))
        if not check(folder, stamp):
            raise ArithmeticError("Invalid block")
        values = reload(folder / "replies.npz", stamp["order"], len(batch))
        if len(values) != len(CONFIGS) * len(PANEL) * len(ROLES):
            raise ArithmeticError("Incomplete block")
        for label, answers in values.items():
            book.setdefault(label, []).extend(answers)
        with (folder / "rows.csv").open(newline="") as stream:
            block = list(csv.DictReader(stream))
        if len(block) != len(batch) * len(values):
            raise ArithmeticError("Wrong number of comparisons")
        rows.extend(block)
        print(
            start,
            len(batch),
            round(clock() - t, 3),
            max(float(r["final"]) for r in block),
            sum(int(r["address"]) for r in block),
            flush=True,
        )
    write("diagonal_validate", rows)
    out = RESULTS / "diagonal_replies.npz"
    save(out, book, hash_order(data))
    if reload(out, hash_order(data), len(data)) != book:
        raise ArithmeticError("Unrecoverable replies")
    totals = []
    for key in CONFIGS:
        for role in ROLES:
            for level, _ in PANEL:
                part = [
                    r for r in rows if (r["config"], r["role"], r["level"]) == (key, role, level)
                ]
                if len({r["case"] for r in part}) != len(data):
                    raise ArithmeticError("Missing or repeated source")
                sums = (
                    "input",
                    "n",
                    "clipped",
                    "square",
                    "legal",
                    "strip",
                    "pairs",
                    "blank",
                    "normalized",
                    "changed",
                    "diff",
                    "address",
                    "answer",
                )
                maxima = ("start", "end", "final")
                totals.append(
                    dict(
                        config=key,
                        role=role,
                        method=part[0]["method"],
                        level=level,
                        requests=len(part),
                        **{k: sum(int(r[k]) for r in part) for k in sums},
                        **{k: max(float(r[k]) for r in part) for k in maxima},
                    )
                )
    write("diagonal_summary", totals)
    for r in totals:
        if r["level"] == "center":
            print(r, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in (["pilot"], ["valid"]):
        raise ValueError("Use pilot or valid")
    run(sys.argv[1] == "pilot")
