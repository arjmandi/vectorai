"""Frozen unlabeled inputs and an auditable private archive of numerical word fields."""

import json

import numpy as np
from tokenizers import Tokenizer

from src.azalea import STEPS, Owner, shortlist
from src.data import CACHE
from src.guten import Shelf
from src.guten_joint import VARIANTS, dispatch
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .guten_capture import fingerprint, load
from .guten_data import catalog, inputs, require
from .rooted_data import tab

HOME = CACHE / "azalea"


def path(m):
    return HOME / (m["book"] + ".npz")


def inventory():
    check_seals("GUTEN-DATA", "GUTEN-OBSERVATIONS", "GUTEN-JOINT")
    model = fingerprint(set(VARIANTS.values()))
    ordered = [m for s in ("train", "val", "test") for m in catalog(s)]
    receipts = {r["book"]: r for r in tab("guten_capture")}
    require(len(receipts) == len(ordered) == 100)
    for m in ordered:
        r = receipts[m["book"]]
        require(r["input"] == m["input"] and r["models"] == model and m["split"] == r["split"])
    return ordered, receipts


def build(m, r):
    s, d = load(m, r["models"])
    require(s["book"]["sha"] == r["sha"])
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    t = Tokenizer.from_file(str(CACHE / "ettin" / "tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    keep = shortlist(d)

    def picked(k):
        return np.take_along_axis(d[k], keep, axis=1)

    calls = dispatch(shelf, book.questions, picked("ids"), False, t, 512)
    lo, hi = picked("lo").ravel(), picked("hi").ravel()
    mask = np.zeros(len(lo), "i")
    lengths = np.zeros(len(lo), "i")
    owners = []
    for c in calls:
        owners.append(Owner.from_call(shelf, c))
        if lo[c.at] + mask[c.at] != c.left:
            raise ValueError("Check sequence of physical reads")
        mask[c.at] += c.right - c.left
        lengths[c.at] += c.length
    require(len(lo) == 30 * STEPS and np.array_equal(mask, hi - lo))
    require(
        np.array_equal(lengths, np.take_along_axis(d["modern_work"][:, :, 0], keep, axis=1).ravel())
    )
    return (
        dict(
            keep=keep,
            lo=lo,
            hi=hi,
            ptr=np.r_[0, np.cumsum(mask)],
            reference=picked("reply_modern").ravel(),
        ),
        calls,
        owners,
    )


def read(m, r=None):
    f = path(m)
    stamp = json.loads(f.with_suffix(".json").read_bytes())
    require(
        m["book"] == stamp["book"] and m["input"] == stamp["input"] and m["split"] == stamp["split"]
    )
    require(digest(f) == stamp["sha"] and f.stat().st_size == stamp["bytes"])
    if r is not None:
        require({k: str(v) for k, v in stamp.items()} == r)
    with np.load(f) as z:
        a = {k: z[k] for k in z.files}
    require(a["values"].shape == (stamp["words"], 424) and a["values"].dtype == np.float16)
    require(a["keep"].shape == (30, STEPS) and np.array_equal(np.diff(a["ptr"]), a["hi"] - a["lo"]))
    require(np.isfinite(a["values"]).all() and np.isfinite(a["score"]).all())
    require(np.array_equal(a["ptr"][[0, -1]], [0, stamp["words"]]))
    return stamp, a
