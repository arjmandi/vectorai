"""Independent book-level evaluation. A method name is locked separately for each reader."""

import hashlib
import json
import sys

import numpy as np

from src.clause_data import RESULTS, ROOT, read
from src.sheet_grade import ballots, document, intervals, summarize

from .clause_calibrate import outfile
from .clause_grade import lock as verify_split
from .common import write
from .sheet_menu import CAPS, READERS, predictions

CARDS = ROOT / "output" / "sheet"


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def select(rows, family):
    options = [v for v in rows if v["family"] == family and v["nested"] and v["cap"] == "average"]
    return min(options, key=lambda r: (-r["signed"], r["method"]))["method"]


def plans(s):
    out = [
        ("joint", m)
        for m in (
            s["direct"],
            "joint_off",
            "joint_single",
            "joint_front",
            "joint_low",
            s["field"],
            "joint_linear",
            "joint_tangent",
            "ratio_signed_1.0",
            "split_refill_reverse",
            "equal_reverse",
            "signed_reverse",
            "secant_reverse",
            "marginal_1.0",
            "field_price",
            "field_sum_reverse",
        )
    ]
    out += [(s["field"], s["direct"]), ("joint_front", "joint_single")]
    return list(dict.fromkeys(out))


def run(model, phase):
    if model not in READERS or phase not in ("pilot", "dev", "test"):
        raise ValueError("Check evaluation panel")
    fold = "dev" if phase == "pilot" else phase
    book = read(fold)
    n = 3 if phase == "pilot" else len(book)
    with np.load(predictions(model, phase)) as f:
        methods = f["methods"].tolist()
        family = f["family"].tolist()
        masks = f["displays"]
    with np.load(outfile(model, fold)) as f:
        guess = f["guess"]
    if masks.shape != (99, len(CAPS), book.ptr[n]):
        raise ValueError("Wrong number of planned views")
    selection = CARDS / f"{model}.json"
    tag = f"{model}_{phase}"
    if phase == "test":
        verify_split("check")
        spec = json.loads(selection.read_bytes())
        if (
            spec["methods"] != methods
            or spec["family"] != family
            or spec["source"] != sha(RESULTS / f"sheet_{model}_dev.csv")
            or spec["calibrator"] != sha(ROOT / f"output/clauses/{model}.json")
        ):
            raise ValueError("Use the development selection")
    reference = book.marks(release=phase == "test")
    data = []
    for i, r in enumerate(book.rows[:n]):
        data.append(
            document(
                masks[:, :, r],
                reference.marked[r],
                reference.tag[i],
                guess[i],
                book.words[r],
                book.cues[r],
                CAPS,
            )
        )
    rows, summary, raw = summarize(data, methods, family, CAPS)
    if any(v["drop"] != 0 for v in rows if v["nested"]):
        raise ArithmeticError("Failed nesting")
    write(f"sheet_{tag}", rows)
    write(f"sheet_ceiling_{tag}", summary)
    if phase != "test":
        spec = dict(
            methods=methods,
            family=family,
            source=sha(RESULTS / f"sheet_{tag}.csv"),
            calibrator=sha(ROOT / f"output/clauses/{model}.json"),
            direct=select(rows, "direct"),
            field=select(rows, "field"),
        )
        if phase == "dev":
            CARDS.mkdir(exist_ok=True, parents=True)
            selection.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    resamples = ballots(n)
    contrasts = intervals(raw, methods, plans(spec), CAPS, resamples)
    np.savez_compressed(RESULTS / f"sheet_marks_{tag}.npz", methods=methods, **raw)
    write(f"sheet_diff_{tag}", contrasts)
    chosen = [
        y
        for y in rows
        if y["cap"] == "average"
        and y["method"] in ("joint", "joint_off", spec["direct"], spec["field"])
    ]
    print(
        tag,
        spec["direct"],
        spec["field"],
        [(y["method"], round(y["signed"], 5)) for y in chosen],
        flush=True,
    )


def compare(phase):
    tables = {}
    for m in READERS:
        with np.load(RESULTS / f"sheet_marks_{m}_{phase}.npz") as f:
            tables[m] = dict(f)
    names = list(tables)
    t = tables["shared"]
    for a in tables.values():
        np.testing.assert_array_equal(a["methods"], t["methods"])
        np.testing.assert_array_equal(a["count"], t["count"])
    loc = t["methods"].tolist().index("joint")
    pooled = np.stack([a["groups"][:, loc] for a in tables.values()], axis=1)
    raw = dict(count=t["count"], groups=pooled)
    contrasts = intervals(
        raw, names, [("shared", "external"), ("shared", "lexical")], CAPS, ballots(len(t["count"]))
    )
    write(f"sheet_readers_{phase}", contrasts)


if __name__ == "__main__":
    if sys.argv[2:] == ["compare"]:
        compare(sys.argv[1])
    else:
        for reader in sys.argv[2:] or READERS:
            run(reader, sys.argv[1])
