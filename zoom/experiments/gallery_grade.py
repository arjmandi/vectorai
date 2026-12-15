"""Grade frozen galleries, validate source masks and measure which constraints bind."""

import hashlib
from pathlib import Path

import numpy as np

from src.data import RESULTS
from src.gallery import charge
from src.gallery_bound import requirements

from . import window_grade as previous
from .gallery_choices import FILE
from .gallery_data import FEES, RULES, limits, questions
from .volume_data import gold

SAVED = RESULTS / "gallery_counts.npz"


def loaded():
    token = Path("GALLERY_SCREENS.sha256").read_text().split()[0]
    if token != hashlib.sha256(FILE.read_bytes()).hexdigest():
        raise ValueError("Check decision digest")
    with np.load(FILE) as f:
        choices = {k: f[k] for k in f.files}
    for actual, expect in (
        (choices["rule"], RULES),
        (choices["fee"], FEES),
        (choices["limit"], limits()),
    ):
        if not np.array_equal(actual, expect):
            raise ValueError("Check order")
    return choices


def check(gallery, groups, x, k):
    b = gallery.boundaries
    cap = limits()
    ceiling = requirements(b, groups, FEES, 4)
    one, charge_limit = ceiling.scores(cap)
    if not np.array_equal(one[-1], charge_limit[0]):
        raise ArithmeticError("Four runs should always suffice here")
    labels = np.unpackbits(x["mask"][k], axis=-1, count=len(gallery.positions)).astype(bool)
    obs = np.zeros(labels.shape[:-1], dtype=np.int8)
    for j, h in enumerate(FEES):
        all_words = gallery.expand(labels[j], h)
        if np.any(all_words[:, :-1] & ~all_words[:, 1:]):
            raise ArithmeticError("Dropped text")
        for group in groups:
            obs[j] += all_words[:, :, group].any(axis=2)
        words, runs, invoice = charge(b, all_words, h)
        for key, data in (
            ("words", words),
            ("runs", runs),
            ("paid", invoice),
            ("gain", labels[j] @ gallery.mass),
        ):
            if not np.array_equal(data, x[key][k, j]):
                raise ArithmeticError("Different receipt")
        if np.any(obs[j] > charge_limit[j]) or np.any(invoice > cap):
            raise ArithmeticError("Geometry violation")
    unmet = len(groups) != ceiling.maximum
    base = ceiling.reserve[-1] if not unmet else np.full(4, -1)
    rates = ceiling.jumps[-1] if not unmet else np.full(len(FEES), -1)
    return dict(
        scores=obs,
        best_windows=one.astype(np.int8),
        best_linked=charge_limit.astype(np.int8),
        min_pieces=-1 if unmet else int(ceiling.minimum[-1]),
        min_words=base,
        min_cost=rates,
        counts=len(groups),
    )


def run():
    x = loaded()
    records = []
    last = None
    for k, (book, i, gallery) in enumerate(questions()):
        if last != book:
            y = gold(book)
            last = book
            print(k, book, flush=True)
        if x["index"][k] != i or x["book"][k] != book:
            raise ArithmeticError("Unexpected order")
        groups = [y["aligned"][t] for t in y["target"][i]]
        records.append(
            dict(
                book=book,
                index=i,
                eligible=book != 37 and bool(all(groups)),
                **check(gallery, groups, x, k),
            )
        )
    out = {k: np.stack([r[k] for r in records]) for k in records[0]}
    with np.load(previous.FILE) as old:
        for key in ("book", "index", "eligible"):
            if not np.array_equal(old[key], out[key]):
                raise ArithmeticError("Question panel differs")
        comparisons = {
            "ceiling_share": out["best_windows"][:, 0],
            "ceiling_separate": out["best_linked"][:, 0],
        }
        for key, q in comparisons.items():
            if not np.array_equal(old["scores"][:, previous.NAMES.index(key)], q):
                raise ArithmeticError("Earlier bounds disagree")
        out["single"] = old["scores"][:, previous.NAMES.index("share_nested")]
        out["old"] = old["scores"][:, previous.NAMES.index("separate")]
    if SAVED.exists():
        with np.load(SAVED) as f:
            if any(not np.array_equal(f[k], v) for k, v in out.items()):
                raise ArithmeticError("Changed evidence scores")
    else:
        np.savez_compressed(SAVED, **out)
    print("verified", out["scores"].shape, out["eligible"].sum(), flush=True)


if __name__ == "__main__":
    run()
