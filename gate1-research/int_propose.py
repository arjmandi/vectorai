"""Emit analysis-only trial regions, without consulting the choices of the reference reader."""

import base64
import json
import zlib

import torch
from int_interval import S
from int_pilot import read_pair
from margin_report import shared
from surface_fit import ROOT

from common import save_json


def entries():
    first = json.loads((ROOT / "int-pilot.json").read_text())["rows"]
    second = json.loads((ROOT / "int-refine.json").read_text())["rows"]
    for row in first:
        if row["success"]:
            yield row, False
        else:
            yield next(r for r in second if (r["i"], r["side"]) == (row["i"], row["side"])), True


def main():
    torch.set_num_threads(1)
    p, public = shared()
    rows = []
    for r, components in entries():
        i, side = r["i"], r["side"]
        tube, packet = read_pair(p, public, i, side, components=components)
        ok, trace, eps = tube.run()
        if not ok or r["digest"] != packet or r["trace"] != trace:
            raise ValueError(f"Trace mismatch on {i} {side}")
        rows.append(
            dict(
                i=i,
                side=side,
                n=tube.n,
                digest=packet,
                individual=components,
                caps=base64.b64encode(zlib.compress(eps.astype("<u4").tobytes(), 9)).decode(
                    "ascii"
                ),
            )
        )
        print(i, side, components, len(trace), "confirmed", flush=True)
        del tube
    save_json(ROOT / "int-witness.json", dict(version=1, S=S, cap=896, rows=rows))


if __name__ == "__main__":
    main()
