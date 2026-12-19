"""Freeze the legal cuts independently of answers on each split of the page panel."""

import hashlib
import sys
import time

import numpy as np

from src.chervil import stream
from src.guten import check
from src.kapok import SIZES
from src.kapok_inputs import stamp
from src.nutmeg import FIELDS, RULES, Structure, merged
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


class Inventory:
    def __init__(self):
        self.items = []
        self.pages = hashlib.sha256()
        self.blocks = hashlib.sha256()

    def add(self, p):
        g = Structure.make(p)
        stamp(self.pages, p)
        self.blocks.update(("\n".join(p.w) + "\n\n").encode())
        self.blocks.update(np.asarray(p.cs, "<i8").tobytes())
        g.stamp(self.blocks)
        self.items.append(g.counts(p))
        return g

    def rows(self, part):
        check(len(self.items) == SIZES[part])
        check(self.pages.hexdigest() == table(f"kapok_{part}_bank")[-1]["inputs"])
        return [
            dict(
                part=part,
                guard=k,
                **dict(zip(FIELDS, map(int, row), strict=True)),
                inputs=self.pages.hexdigest(),
                sha=self.blocks.hexdigest(),
            )
            for k, row in zip(RULES, merged(self.items), strict=True)
        ]

    def verify(self, part):
        check_seals("NUTMEG-" + part.upper() + "-BLOCKS")
        reference = table("nutmeg_" + part + "_blocks")
        check(reference == [{k: str(v) for k, v in r.items()} for r in self.rows(part)])


def run(part, act):
    check(act in ("export", "verify") and part in ("val", "eval"))
    check_seals(
        "NUTMEG-PLAN",
        "NUTMEG-CORE",
        "NUTMEG-BLOCKS-CODE",
        "CARAWAY-SCOPES",
        "CARAWAY-SOURCES",
        "KAPOK-" + part.upper() + "-BANK",
    )
    start = time.perf_counter()
    inventory = Inventory()
    for i, p in enumerate(stream(part), 1):
        inventory.add(p)
        if i % 500 == 0:
            print(part, act, i, round(time.perf_counter() - start, 2), flush=True)
    if act == "export":
        write(f"nutmeg_{part}_blocks", inventory.rows(part))
    else:
        inventory.verify(part)
    print(
        "checked",
        part,
        act,
        len(inventory.items),
        round(time.perf_counter() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
