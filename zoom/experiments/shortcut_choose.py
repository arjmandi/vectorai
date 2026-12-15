"""Select the transfer rule at six layers and export a stable list for common live evaluation."""

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS

from .common import write
from .shortcut_plan import DIR
from .shortcut_train import RULES, prefix

TRANSFER = OUT / "shortcut-transfer.json"
SELECT = OUT / "shortcut-selection.json"


def roles():
    return json.loads(TRANSFER.read_text())["roles"]


def verify(size, kind):
    stem = prefix(size, kind)
    a = pd.read_csv(RESULTS / (stem + ".csv"))
    if len(a) != 5 or not np.array_equal(a.epoch, np.arange(5)):
        raise ValueError("Incomplete fit")
    winner = a.iloc[a.objective.argmax()]
    if not winner.best or a[a.best].iloc[-1].epoch != winner.epoch:
        raise ArithmeticError("Incorrect checkpoint")
    with (DIR / (stem + ".safetensors")).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == winner.sha256
    return dict(
        name=stem,
        size=size,
        kind=kind,
        epoch=int(winner.epoch),
        filename=stem + ".safetensors",
        objective=winner.objective,
        f1=winner.f1,
        hit=winner.hit,
        late=winner.late_f1,
        hard=winner.hard_f1,
        exact=winner.em,
        answer_change=winner.answer_change,
        train=a.training_seconds.sum(),
        elapsed=a.total.max(),
        tokens=int(a.padded.sum()),
        parameters=int(winner.parameters),
        bytes=int(winner.bytes),
        sha256=winner.sha256,
    )


def order(rows):
    return sorted(rows, key=lambda a: (-a["objective"], a["epoch"], a["size"], a["kind"]))


def transfer():
    rows = order([verify(6, k) for k in RULES])
    write("shortcut_six", rows)
    choice = rows[0]["kind"]
    other = (
        choice
        if choice != "plain"
        else next(y["kind"] for y in rows if y["kind"] in ("boundary", "both"))
    )
    TRANSFER.write_text(json.dumps(dict(choice=choice, roles=["plain", other]), indent=2) + "\n")
    print("plain", other, flush=True)


def select():
    name = "inside_schedules"
    first = pd.read_csv(RESULTS / (name + ".csv")).iloc[0]
    assert first.arm == "uncut"
    rows = order([verify(n, k) for n in (6, 4, 8) for k in (RULES if n == 6 else roles())])
    write("shortcut_winners", rows)
    chosen = {}
    for label, q, h in (("primary", 0.0035, 0.0025), ("strict", 0.0, 0.0), ("one", 0.01, 0.01)):
        ok = [v for v in rows if v["f1"] >= first.f1 - q and v["hit"] >= first.hit - h]
        selected = min(ok, key=lambda v: v["size"]) if ok else rows[0]
        chosen[label] = dict(name=selected["name"], passed=bool(ok), f1_cut=q, hit_cut=h)
    SELECT.write_text(json.dumps(dict(chosen=chosen, rows=rows), indent=2) + "\n")
    print(
        pd.DataFrame(rows)[["name", "epoch", "objective", "f1", "hit", "train"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["transfer"]:
        transfer()
    elif sys.argv[1:] == ["select"]:
        select()
    else:
        raise ValueError("Expected transfer or select")
