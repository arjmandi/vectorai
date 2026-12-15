"""Separate verified opening from serving a known fixed view and from writing the manuscript."""

import gc
import time

import numpy as np
import orjson
import zstandard as zstd

from src.data import RESULTS, key
from src.reading_card import Card

from .common import write
from .ladder_audit import CARDS
from .ladder_data import MAIN, NEW, ROOT


def inventory(part):
    fn = RESULTS / f"ladder_audit_{part.removeprefix('ladder_')}_cards.json"
    plans = orjson.loads(fn.read_bytes())
    # Only the body and identifier in this existing, isolated file are used.
    records = orjson.loads((ROOT / f"held-{part}.json").read_bytes())
    return [
        (x["id"], x["body"], {k: bytes.fromhex(v) for k, v in p["cards"].items()})
        for x, p in zip(records, plans, strict=True)
        if x["id"] == p["id"]
    ]


def main():
    data = {p: inventory(p) for p in NEW}
    assert [len(x) for x in data.values()] == [360, 300, 240, 144, 176]
    rng = np.random.default_rng(1284)
    report = []
    trials = []
    for group, parts in (("main", MAIN), ("transfer", NEW[-1:])):
        cases = [entry for part in parts for entry in data[part]]
        for name in CARDS:
            pair = [(source, plans[name]) for _, source, plans in cases]
            opened = [Card.open(source, code) for source, code in pair]
            cached = [[card.display(k) for k in range(3)] for card in opened]
            flat = [(j, k) for k in range(3) for j in range(len(pair))]
            order = [flat[k] for k in rng.permutation(len(flat))]
            old = sum(len(cached[j][k]) for j, k in order)
            raw = [body.encode() for body, _ in pair]
            compress = zstd.ZstdCompressor(level=7)
            indices = orjson.dumps([card.layers for card in opened])
            outputs = orjson.dumps(cached)
            blob = b"".join(code for _, code in pair)
            info = dict(
                group=group,
                method=name,
                n=len(pair),
                views=len(order),
                body_bytes=sum(map(len, raw)),
                zstd_body=sum(len(compress.compress(x)) for x in raw),
                cards=len(blob),
                zstd_cards=len(compress.compress(blob)),
                address_json=len(indices),
                cached_json=len(outputs),
                zstd_cached=len(compress.compress(outputs)),
                fingerprint=key(blob.hex()),
            )

            def reopen(pair=pair):
                return [Card.open(s, p) for s, p in pair]

            def read(opened=opened, order=order):
                return [opened[j].display(k) for j, k in order]

            def stored(cached=cached, order=order):
                return [cached[j][k] for j, k in order]

            funcs = {"open": reopen, "render": read, "cached": stored}
            assert read() == stored()
            gc.collect()
            times = {k: [] for k in funcs}
            for h in range(9):
                for job in rng.permutation(list(funcs)).tolist():
                    a = time.perf_counter()
                    ans = funcs[job]()
                    duration = time.perf_counter() - a
                    if job == "open":
                        assert len(ans) == len(pair)
                    else:
                        assert sum(map(len, ans)) == old
                    del ans
                    trials.append(
                        dict(group=group, method=name, job=job, repeat=h, seconds=duration)
                    )
                    times[job].append(duration)
            info.update({k: np.median(v) for k, v in times.items()})
            report.append(info)
            print(group, name, info["n"], info["cards"], round(info["render"], 6), flush=True)
    write("ladder_cards", report)
    write("ladder_cards_clock", trials)


if __name__ == "__main__":
    main()
