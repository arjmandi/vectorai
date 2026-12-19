"""Recreate the already scored development payloads for source-independent audits."""

import hashlib
import json

from angular_wire import tag, write
from counter_data import split
from counter_screen import PROFILE, RATES, observe
from relation_assets import shared
from surface_fit import CACHE, ROOT

DEST = CACHE / "counter-probe"


def filename(i, cap, version):
    return DEST / f"{i:02}-{cap}-{version}.bin"


def main():
    bank = shared()
    sets, _ = split(bank[1])
    seen = json.loads((ROOT / "counter-screen.json").read_text())
    reference = {(r["i"], r["cap"]): r for r in seen["records"]}
    DEST.mkdir(parents=True, exist_ok=True)
    total = 0
    for i, docs in enumerate(sets["dev"]):
        for version, raw in zip(("before", "after"), docs, strict=True):
            g, x, _, region = observe(bank, raw)
            for cap in RATES:
                w, _ = write(bank[2], g, x, cap, region=region, **PROFILE)
                wt = tag(w, "field")
                assert hashlib.sha256(wt).hexdigest() == reference[i, cap][version]["digest"]
                filename(i, cap, version).write_bytes(wt)
                total += 1
    print(total, "development packet checks passed", flush=True)


if __name__ == "__main__":
    main()
