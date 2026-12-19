"""Independent CPU logits and training-only incidence counts for the marker intervention."""

import sys

import numpy as np

from src.guten import check
from src.lilac import structure
from src.lobelia import BACKBONE, HOME, eligibility, marks, origin, panel
from src.myrtle import labels
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import dataset

PATH = HOME / "reference.npz"


def points(p):
    return np.argsort(p.length, kind="stable")[
        np.linspace(0, len(p.length) - 1, 48).round().astype(int)
    ]


def record(p):
    import torch
    import transformers
    from transformers import DebertaV2ForSequenceClassification

    torch.set_num_threads(1)
    model = DebertaV2ForSequenceClassification.from_pretrained(
        BACKBONE, local_files_only=True, dtype=torch.float32
    )
    check(model.config.id2label == {0: "entailment", 1: "neutral", 2: "contradiction"})
    model.eval()
    ix = points(p)
    out = []
    with torch.inference_mode():
        for batch in ix.reshape(3, 16):
            ids, mask = p.inputs(batch)
            z = model(
                input_ids=torch.from_numpy(ids).long(), attention_mask=torch.from_numpy(mask).long()
            ).logits
            out.append(z.numpy()[:, [0, 2, 1]])
    z = np.concatenate(out)
    check(np.isfinite(z).all() and z.shape == (48, 3))
    sha = save(PATH, dict(index=ix, logits=z))
    return dict(
        n=len(z),
        min=p.length[ix].min(),
        max=p.length[ix].max(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        sha=sha,
    )


def reopen():
    check_seals("LOBELIA-REFERENCE")
    (r,) = table("lobelia_reference")
    check(digest(PATH) == r["sha"])
    with np.load(PATH) as z:
        return z["index"], z["logits"]


def profile(p):
    raw = dataset("train")
    y = labels(raw)
    index = np.asarray([[g[i] for i in range(4)] for g in structure(raw).values()])
    check(index.size == len(y) == 5832)
    result = []
    for j, w in enumerate((48, 112, 224), 1):
        kept = both = one = unknown = changed = shifted = overlap = possible = covered = 0
        for start in range(0, len(index), 4):
            ix = index[start : start + 4].ravel()
            ids, mask = p.inputs(p.lookup[ix, j])
            a, b = marks(ids)
            check(not (a & ~mask[:, None, :]).any())
            q = y[ix]
            valid = eligibility(q, a)
            check(np.array_equal(eligibility(q, b), valid))
            z = q.reshape(-1, 4)
            candidate = np.triu(
                (z[:, :, None] >= 0) & (z[:, None, :] >= 0) & (z[:, :, None] != z[:, None, :]), 1
            )
            possible += candidate.sum()
            covered += valid.any((1, 2)).sum()
            unknown += (valid & ((z[:, :, None] == 2) | (z[:, None, :] == 2))).sum()
            hits = a.sum(2).reshape(-1, 4, 4)
            m = (hits > 0).astype(int)
            sides = m + m.transpose(0, 2, 1)
            kept += valid.sum()
            both += (valid & (sides == 2)).sum()
            one += (valid & (sides == 1)).sum()
            active = (valid | valid.transpose(0, 2, 1)).reshape(-1, 4)
            changed += a[active].sum()
            overlap += (a & b)[active].sum()
            shifted += b[active].sum()
        check(kept == both + one and changed == shifted and 0 <= overlap <= changed)
        result.append(
            dict(
                width=w,
                groups=len(index),
                pairs=possible,
                eligible=kept,
                identical=possible - kept,
                one=one,
                both=both,
                unknown=unknown,
                eligible_groups=covered,
                marked=changed,
                moved=shifted,
                overlap=overlap,
            )
        )
        print(result[-1], flush=True)
    return result


def execute(act):
    check(act in ("export", "verify"))
    check_seals(
        "LOBELIA-PLAN",
        "LOBELIA-FIT-PLAN",
        "LOBELIA-CORE",
        "LOBELIA-INPUT-CODE",
        "LOBELIA-REFERENCE-CODE",
    )
    origin()
    p = panel("train")
    check(act == "export" or PATH.exists())
    for name, value in (("marks", profile(p)), ("reference", [record(p)])):
        k = "lobelia_" + name
        if act == "export":
            write(k, value)
        check(table(k) == [{j: str(t) for j, t in row.items()} for row in value])
        print(k, "checked", flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
