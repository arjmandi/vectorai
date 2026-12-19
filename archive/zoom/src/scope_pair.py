"""Anonymous editions and questions for the matched scope-edit diagnostic."""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
HOME = ROOT / "tmp" / "scope_pair"
EDITIONS = (0, 1)
ROLES = ("plain", "yes", "no", "don't know")
QUESTIONS = 1568
PASSAGES = 700
SEED = 681387
TIMES = (1, 2)
WRITERS = (
    "fixed_ordinary256",
    "fixed_slope256",
    "fixed_more256",
    "fixed_tangent256",
    "direct256",
    "field256",
    "split256",
)
SOLVERS = ("direct", "draw2", "draw33", "draw65537", "grid33")
PRIMARY = "fixed_slope256"
CONTROL = "fixed_ordinary256"


def check(ok, *message):
    if not ok:
        raise ValueError(message or "Invalid scope experiment")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lock(*files):
    for stem in files:
        entries = (ROOT / (stem + ".sha256")).read_text().splitlines()
        check(entries, stem)
        for t in entries:
            k, p = t.split("  ", 1)
            check(k == sha(ROOT / p), p)


def stamp(obj):
    h = hashlib.sha256()
    for k, item in sorted(obj.items()):
        x = np.ascontiguousarray(item)
        check(not x.dtype.hasobject)
        h.update(str((k, x.dtype.str, x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def read(key):
    with (OUT / ("scope_pair_" + key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def emit(key, rows, mode):
    check(mode in ("export", "verify", "replay") and rows)
    check(all(list(t) == list(rows[0]) for t in rows))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    p = OUT / ("scope_pair_" + key + ".csv")
    if mode == "export" and not p.exists():
        with p.open("xb") as f:
            f.write(buf.getvalue().encode())
    if mode == "replay":
        for j, (before, after) in enumerate(
            zip(read(key), csv.DictReader(io.StringIO(buf.getvalue())), strict=True)
        ):
            check(list(before) == list(after))
            for k, x in before.items():
                y = after[k]
                if x != y:
                    check(not (x.lstrip("-").isdigit() and y.lstrip("-").isdigit()))
                    check(np.isclose(float(x), float(y), atol=1.0e-8, rtol=3.0e-9), key, k, j)
    else:
        check(p.read_bytes() == buf.getvalue().encode(), p)


def save(path, data, mode):
    check(mode in ("export", "verify"))
    if mode == "export" and not path.exists():
        tmp = path.with_suffix(".pending")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **data)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as z:
        check(set(z) == set(data))
        for k, x in data.items():
            check(np.array_equal(z[k], x), path, k)


def assemble(raw, seed=SEED):
    """Use only the two texts, question, group and edit IDs. Labels are unavailable."""
    seen = {}
    groups = {}
    for i, r in enumerate(raw):
        p = r["PassageID"]
        g = (p, r["QuestionID"])
        e = r["PassageEditID"]
        view = seen.setdefault(p, {})
        check(view.setdefault(e, r["sentence1"]) == r["sentence1"])
        d = groups.setdefault(g, {})
        check(e not in d)
        d[e] = i
    ids = {p: j for j, p in enumerate(seen)}
    direction = np.random.default_rng(seed).integers(0, 2, size=len(ids))
    texts = [[], []]
    singles = 0
    for p, d in seen.items():
        check(0 in d or 2 in d)
        singles += int(0 not in d or 2 not in d)
        first = d.get(0, d.get(2))
        r = d.get(2, first)
        t = direction[ids[p]]
        texts[t].append(first)
        texts[1 - t].append(r)
    keys = []
    owner = []
    pairs = []
    for (p, _qid), g in groups.items():
        if 0 not in g or 2 not in g:
            continue
        a, b = g[0], g[2]
        q = raw[a]["sentence2"]
        check(q and q == raw[b]["sentence2"])
        owner.append(ids[p])
        pairs.append((b, a) if direction[ids[p]] else (a, b))
        keys.extend([q, *[q + " Answer: " + v + "." for v in ROLES[1:]]])
    info = dict(
        passages=len(ids),
        missing=singles,
        groups=len(groups),
        paired=len(pairs),
        excluded=len(groups) - len(pairs),
        assignment=int(direction.sum()),
        unique=len(set(keys)),
        represented=len(set(owner)),
    )
    return (
        dict(a=texts[0], b=texts[1], queries=keys),
        np.array(owner, "i"),
        np.array(pairs, "i"),
        info,
    )


def paths():
    return HOME / "texts.json", HOME / "private.npz"


def encoded(part):
    check(part in ("a", "b", "queries"))
    meta = next(r for r in read("encoding") if r["part"] == part)
    obj = {}
    for tag in (
        ("k", "v", "ptr", "hidden", "centroid") if part != "queries" else ("q", "ptr", "hidden")
    ):
        f = HOME / f"{part}-{tag}.npy"
        check(f.is_file())
        obj[tag] = np.load(f, allow_pickle=False, mmap_mode="r")
    check(stamp(obj) == meta["digest"], part)
    return obj


def packed_docs():
    t, _ = paths()
    check(sha(t) == read("inputs")[0]["texts"])
    return json.loads(t.read_bytes())
