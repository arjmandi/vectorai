"""Censored measurements of one request at a time. Public data are inventories only."""

import sys

import numpy as np

from src.begonia import FAMILIES, describe, features
from src.clover_store import load
from src.data import CACHE
from src.guten import check
from src.lilac import visible
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import dataset

HOME = CACHE / "begonia"
PARTS = ("train", "dev", "test")


def path(part):
    check(part in PARTS)
    return HOME / (part + ".npz")


def inventory(part):
    check_seals(
        "BEGONIA-PLAN",
        "BEGONIA-EVIDENCE",
        "BEGONIA-SOURCE",
        "LILAC-INPUT-CODE",
        "BLUEBELL-READ-CODE",
        "BLUEBELL-" + part.upper() + "-READ",
    )
    large = load("daisy", part)
    chunks = table("bluebell_" + part + "_read")
    health = table("daisy_" + part + "_read")
    x = []
    start = 0
    for r in chunks:
        check(int(r["start"]) == start and r["part"] == part)
        end = start + int(r["questions"])
        f = CACHE / "bluebell" / (part + "-" + str(start) + ".npz")
        check(digest(f) == r["sha"])
        with np.load(f) as z:
            check(np.array_equal(z["words"], large.words[start:end]))
            small = z["logp"][z["lookup"]]
        check(small.shape == (end - start, 4, 7, 3, 2) and np.isnan(small[:, :, 4:, 2, :]).all())
        # No third label exists for the three two-way prompts. Exclude that slot
        # from every feature and use a finite sentinel for exact disk verification.
        small[:, :, 4:, 2, :] = 0
        check(np.isfinite(small).all())
        x.append(small)
        start = end
    words, language = zip(*(describe(visible(r)) for r in dataset(part)), strict=True)
    check(start == len(words) and np.array_equal(words, large.words))
    d = dict(
        words=large.words,
        language=np.asarray(language, "f"),
        small=np.concatenate(x),
        large=large.values[large.lookup].astype("f"),
    )
    check(d["language"].shape == (start, 4, 63) and np.isfinite(d["large"]).all())
    widths = {k: features(d, k).shape[-1] for k in FAMILIES}
    reads = (np.diff(large.words, axis=1) > 0).sum(0)
    return d, dict(
        part=part,
        n=start,
        **widths,
        new48=reads[0],
        new112=reads[1],
        new224=reads[2],
        daisy=len(large.values),
        daisy_tokens=sum(int(r["physical"]) for r in health),
        daisy_compute=sum(float(r["compute"]) for r in health),
        bluebell=sum(int(r["physical"]) for r in chunks),
        bluebell_tokens=sum(int(r["inputs"]) for r in chunks),
        bluebell_seconds=sum(float(r["seconds"]) for r in chunks),
    )


def data(part):
    check_seals("BEGONIA-INPUTS")
    (r,) = [q for q in table("begonia_inputs") if q["part"] == part]
    check(digest(path(part)) == r["sha"])
    with np.load(path(part)) as z:
        return dict(z)


def output(name, rows, export):
    if export:
        write("begonia_" + name, rows)
    check([{k: str(v) for k, v in r.items()} for r in rows] == table("begonia_" + name))
    print(name, len(rows), "checked", flush=True)


def execute(act):
    check(act in ("export", "verify"))
    HOME.mkdir(exist_ok=True)
    rec = []
    for part in PARTS:
        d, r = inventory(part)
        check(path(part).exists() or act == "export")
        r.update(sha=save(path(part), d), size=path(part).stat().st_size)
        check(r["bluebell"] == 7 * r["daisy"])
        print(r, flush=True)
        rec.append(r)
        del d
    output("inputs", rec, act == "export")


if __name__ == "__main__":
    execute(*sys.argv[1:])
