"""Recheck the symmetric role test. Public audit requires only the Python library."""

import argparse
import csv
import io
import json
import re
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
METHODS = (
    "bag",
    "hidden",
    "projected",
    "weighted",
    "gradient_exact",
    "diffusion",
    "role_field",
    "role_lookup",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def other(names, question):
    """Answer given the unordered set of proper names and the person in the question."""
    asked = question.removesuffix("?").split()[-1]
    require(len(names) == 2 and asked in names, "expected exactly two people")
    return next(iter(names - {asked}))


def validate(rows):
    require(len(rows) == 256, "incomplete panel")
    checked = []
    for i in range(0, len(rows), 2):
        pair = rows[i : i + 2]
        records = [pair[0]["record0"], pair[0]["record1"]]
        names = {x for sentence in records for x in re.findall(r"[A-Z][a-z]+", sentence)}
        facts = []
        for record in records:
            fact = re.fullmatch(
                r"([A-Z][a-z]+) (gave|handed|sent|passed) the ([a-z]+) to ([A-Z][a-z]+)\.", record
            )
            require(fact, "unrecognized record")
            facts.append(fact.groups())
        a, v, item, b = facts[0]
        require(a != b and facts[1] == (b, v, item, a), "records must be reversals")
        require(
            Counter(re.findall(r"\w+", records[0])) == Counter(re.findall(r"\w+", records[1])),
            "word bags differ",
        )
        require(
            {r["question"] for r in pair} == {f"Who received the {item} from {p}?" for p in (a, b)},
            "mismatched queries",
        )
        for r in pair:
            require(
                r["pair"] == i // 2 + 1 and [r["record0"], r["record1"]] == records,
                "misjoined records",
            )
            sender = r["question"][:-1].split()[-1]
            (slot,) = [j for j, sentence in enumerate(records) if sentence.split()[0] == sender]
            require(slot == r["correct"] and r["reference"] == facts[slot][-1], "incorrect label")
            require(
                all(type(r[m]) is int and r[m] in (0, 1) for m in METHODS), "invalid prediction"
            )
            checked.append(dict(r, first=slot, other=other(names, r["question"])))
    return checked


def summary(checked):
    with (RESULTS / "swaps.csv").open(newline="") as src:
        original = {r["method"]: r for r in csv.DictReader(src)}
    require(set(original) == set(METHODS), "missing original method")
    for m in (*METHODS, "first", "other"):
        is_slot = m != "other"
        y = [r[m] == r["correct" if is_slot else "reference"] for r in checked]
        count = Counter(int(a) + int(b) for a, b in zip(y[::2], y[1::2], strict=True))
        if m in original:
            prev = original[m]
            require(
                (
                    int(prev["n"]),
                    int(prev["correct"]),
                    int(prev["pairs_both"]),
                    float(prev["accuracy"]),
                )
                == (len(y), sum(y), count[2], sum(y) / len(y)),
                m,
            )
        yield dict(
            target="source" if is_slot else "name",
            method=m,
            n=len(y),
            correct=sum(y),
            neither=count[0],
            one=count[1],
            both=count[2],
            changed_from_projection=sum(r[m] != r["projected"] for r in checked) if is_slot else "",
            changed_from_exact=sum(r[m] != r["gradient_exact"] for r in checked) if is_slot else "",
        )


def recompute(checked):
    import numpy as np
    import torch

    from src.encoder import Encoder
    from src.field import RHO, WEIGHTS, exact_root, load, neural_root
    from src.memory import encode_level

    torch.set_num_threads(1)
    enc = Encoder()
    docs = [r[k] for r in checked[::2] for k in ("record0", "record1")]
    for x, y in zip(docs[::2], docs[1::2], strict=True):
        require(Counter(enc.tok.encode(x)) == Counter(enc.tok.encode(y)), "token bags differ")
    model = load()
    h = enc.features(docs)["hidden"]
    q = enc.features([r["question"] for r in checked])["hidden"]
    require(
        np.array_equal(WEIGHTS, np.array([0.7, 0.1, 0.1, 0.1], "f")) and RHO == 0.45,
        "parameters changed",
    )
    for rev in (0, 1):
        ids = np.arange(len(docs)).reshape(-1, 2)[:, :: 1 - 2 * rev]
        hidden, scores, params = [], [], []
        for n, ix in enumerate(ids):
            level = encode_level(h[ix], np.ones(2, dtype=int), 1)
            require(np.array_equal(level.edges, [[0, 0, 1, 1], [1, 0, 1, 0]]), "incompatible graph")
            query = q[2 * n : 2 * n + 2]
            s, b = level.params(query)
            hidden.append(query @ h[ix].T)
            scores.append(s)
            params.append(b)
        s, b = np.concatenate(scores), np.concatenate(params)
        explicit = np.repeat(
            np.array([[1.0 if r["first"] == j ^ rev else -1.0 for j in (0, 1)] for r in checked])[
                ..., None
            ],
            4,
            axis=2,
        )
        methods = dict(
            hidden=np.concatenate(hidden),
            projected=s,
            weighted=b @ WEIGHTS,
            gradient_exact=exact_root(b),
            diffusion=neural_root(model, b),
            role_field=neural_root(model, explicit),
        )
        for m, z in methods.items():
            require(z.shape == (256, 2) and np.isfinite(z).all(), m)
            original = np.array([r[m] for r in checked])
            decision = np.argmax(z, axis=1) ^ rev
            gap = np.abs(z[:, 0] - z[:, 1])
            changes = int(np.sum(decision != original))
            if not rev:
                require(changes == 0, "original choices changed for " + m)
            yield dict(
                order="reversed" if rev else "original",
                method=m,
                n=len(checked),
                correct=int(sum(decision == [r["correct"] for r in checked])),
                changed=changes,
                ties=int((gap == 0).sum()),
                min_margin=f"{gap.min():.6g}",
                below_floor=int((s.std(-1) < 1e-5).sum()),
                max_signed_bias_error=f"{np.max(np.abs(b - np.sign(b) * 0.65)):.6g}",
            )


def result(stem, rows, export):
    items = list(rows)
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=items[0], lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    blob = out.getvalue().encode()
    file = RESULTS / f"attribution_{stem}.csv"
    if export:
        with file.open("xb") as f:
            f.write(blob)
    require(file.read_bytes() == blob, f"replay mismatch in {stem}")
    print(out.getvalue(), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encode", action="store_true", help="also use the saved MiniLM and generator"
    )
    parser.add_argument("--export", action="store_true", help="create the audit files once")
    args = parser.parse_args()
    checked = validate(json.loads((RESULTS / "swaps.json").read_bytes()))
    result("roles", summary(checked), args.export)
    if args.encode:
        result("order", recompute(checked), args.export)


if __name__ == "__main__":
    main()
