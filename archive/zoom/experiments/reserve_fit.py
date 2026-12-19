"""Fit and check on the earlier training inputs. No evaluation grades enter."""

from src.beacon_panel import build, development
from src.reserve import KEYS
from src.reserve_model import fit, recover
from src.snell import require
from src.snell_data import Grades, Inputs
from src.velocity_store import check_seals

from .common import write
from .reader_replay import records


def models():
    rows = records("reserve_fit")
    require([(r["name"], int(r["level"])) for r in rows] == list(KEYS), "Lost fitted model")
    return {
        (r["name"], int(r["level"])): recover(r["name"], int(r["level"]), r["sha256"]) for r in rows
    }


def main():
    check_seals(
        "BEACON-PANEL",
        "BEACON-TEST",
        "SNELL-PLAN",
        "SNELL-CORE-CODE",
        "SNELL-FIT-CODE",
        "SNELL-SELECT",
        "RESERVE-PLAN",
        "RESERVE-CORE-CODE",
        "RESERVE-FIT-CODE",
    )
    items = development("tune")
    book = build(*items)
    require(book.n == 3072, "Wrong training set")
    inputs = Inputs(items[0])
    x = inputs.replay(items[1])
    grades = Grades.from_ledger(inputs, book)
    rows = []
    for name, i in KEYS:
        row = fit(name, i, x, grades, book.article)
        rows.append(row)
        print(len(rows), name, i, round(row["seconds"], 3), row["zero"], flush=True)
    write("reserve_fit", rows)
    print("verified", len(models()), sum(r["bytes"] for r in rows), "bytes")


if __name__ == "__main__":
    main()
