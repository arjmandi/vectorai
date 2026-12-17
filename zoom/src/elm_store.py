"""Separate acquisition from answer keys and retain a reproducible order of operations."""

import csv
import io
import json
import random

from .elm import BASES, REFERENCE, Branch, board, choose, reached, screen
from .folio_data import BASE, ROOT, digest, pack
from .vantage_data import articles, require
from .vantage_log import permute
from .vantage_vote import GROUP

HOME = BASE / "elm"
RESULTS = ROOT / "results"
SEED = 201256
PHASES = ("pilot", "screen", "confirm", "transfer")


def save_table(name, rows, verify=False, folder=RESULTS):
    require(rows and all(tuple(r) == tuple(rows[0]) for r in rows))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = buf.getvalue().encode()
    file = folder / f"elm_{name}.csv"
    if file.exists() or verify:
        require(file.read_bytes() == text, "Existing different results at " + name)
    else:
        with file.open("xb") as f:
            f.write(text)


def records(name, folder=RESULTS):
    with (folder / f"elm_{name}.csv").open(newline="") as src:
        return list(csv.DictReader(src))


def selection(phase):
    require(phase in ("screen", "confirm"))
    return [r["method"] for r in records(phase + "_choices")]


def cohort(phase):
    if phase == "pilot":
        return articles("train")[:1]
    if phase == "screen":
        return articles("dev")[:10]
    if phase == "confirm":
        return articles("dev")[10:]
    require(phase == "transfer")
    return articles("train")[1:]


def methods(phase):
    if phase in ("pilot", "screen"):
        return [REFERENCE, *[r.name for r in screen()]]
    if phase == "confirm":
        selected = selection("screen")
        require(len(selected) == len(set(selected)) == 12)
        return [REFERENCE, *selected]
    require(phase == "transfer")
    return board(selection("confirm"))[0]


def sequence(phase, num, n, names):
    require(phase in PHASES and n > 0 and len(names) == len(set(names)))
    rng = random.Random(SEED + num)
    live = phase == "transfer"
    depths = sorted({reached(k) for k in names})
    writers = permute(rng, depths) if live else depths
    work = []
    for i in range(0, n, GROUP):
        for slot, k in enumerate(permute(rng, names) if live else names):
            work.append((i, min(i + GROUP, n), slot, k))
    return writers, work


def paths(phase, article, home=HOME):
    require(phase in PHASES)
    p = home / phase / article.name
    return p.with_suffix(".json"), p.with_suffix(".receipt")


def save(phase, article, x, home=HOME):
    dest, mark = paths(phase, article, home)
    require(not mark.exists(), "Cannot replace a sealed article")
    mark.parent.mkdir(exist_ok=True, parents=True)
    raw = pack(x)
    stamp = pack(dict(phase=phase, article=article.name, sha=digest(raw), bytes=len(raw)))
    for f, y in ((dest, raw), (mark, stamp)):
        tmp = f.with_suffix(".partial")
        tmp.write_bytes(y)
        tmp.replace(f)


def load(phase, article, home=HOME):
    dest, mark = paths(phase, article, home)
    stamp = json.loads(mark.read_bytes())
    raw = dest.read_bytes()
    require(stamp == dict(phase=phase, article=article.name, sha=digest(raw), bytes=len(raw)))
    return json.loads(raw), stamp


def audit(phase, article, names, log):
    ids = article.prefix()
    tails = article.tails()
    p = len(ids)
    n = len(tails)
    require(log["article"] == article.name and log["phase"] == phase)
    require(log["document"] == digest(pack(ids)) == article.doc)
    require(log["questions"] == digest(pack(tails)) == article.questions)
    writers, orders = sequence(phase, article.number, n, names)
    require(log["header"] == digest(pack(log["build"])))
    require(writers == [w["layers"] for w in log["build"]])
    for w in log["build"]:
        require(w["seconds"] > 0 and w["bytes"] == p * 2 * 2 * 8 * 128 * w["layers"])
    require(log["common"] == p * 2 * 8 * 128 * (sum(writers) - max(writers)))
    require(log["peak"] > 0 and log["readout"] >= 0 and log["launch"] >= 0)
    streams = {k: [] for k in names}
    total = 0
    for (a, b, slot, name), r in zip(orders, log["calls"], strict=True):
        require((a, b, slot, name) == tuple(r[k] for k in ("start", "end", "slot", "method")))
        require(len(streams[name]) == a and len(r["answer"]) == b - a)
        require(all(type(v) is int and 0 <= v < 4 for v in r["answer"]))
        require(r["seconds"] > 0 if phase == "transfer" else r["seconds"] is None)
        if name in BASES:
            require(r["positions"] is None)
        else:
            rule = Branch.parse(name)
            for t, z in zip(tails[a:b], r["positions"], strict=True):
                require(len(z) == rule.width and all(type(i) is int for i in z))
                require(0 <= z[0] and sorted(set(z)) == z and z[-1] == len(t) - 1)
                if not rule.taps:
                    require(z == choose(rule, t))
                total += len(z)
        streams[name] += r["answer"]
    require(all(len(s) == n for s in streams.values()))
    require(log["work"] > 0 and log["extra"] >= 0 and log["verify"] >= 0)
    if phase == "transfer":
        require(log["siblings"] == names and log["extra"] > 0)
        require(min(len(tails), GROUP) > 1)
    else:
        require(log["siblings"] == [] and log["extra"] == 0)
    return streams, dict(
        prefix=p,
        ask=sum(map(len, tails)),
        n=n,
        readers=len(names),
        choices=n * len(names),
        active=total,
        calls=len(orders),
        common=log["common"],
        isolation=len(log["siblings"]),
    )
