"""Count paired fixes and losses, replaying actual development packets in isolation."""

import json
from time import perf_counter as clock

import numpy as np
from modifier_fit import DEST
from modifier_grade import MODULES
from modifier_select import DEST as CHOSEN
from public_worker import worker
from qa_report import draws
from scope_sources import prepare
from surface_fit import ROOT, checked

from common import save_json, verify


def main():
    start = clock()
    tok = checked()
    docs, meta = prepare(tok)
    old = json.loads((ROOT / "modifier-fit.json").read_text())["cases"]
    new = json.loads((ROOT / "modifier-select.json").read_text())["cases"]
    cases = []
    with worker(MODULES, "modifier_reader") as c:
        for index, row in enumerate(new):
            i, v, cap = row["i"], row["version"], row["cap"]
            prev = next(r for r in old if (r["i"], r["version"], r["cap"]) == (i, v, cap))
            folder = f"{i}-{v}-{cap}"
            x = docs["dev"][i][v]
            for key in ("field", "single", "fast"):
                reads = {}
                for style in ("base", "freq8", "selected"):
                    if style == "selected":
                        path = CHOSEN / folder / key
                        sha = row["winners"][key]["digest"]
                    else:
                        path = DEST / folder / f"{style}-{key}"
                        sha = prev["profiles"][style]["files"][key]
                    y = c.ask(verify(path, sha).read_bytes(), [])["ids"]
                    if y.shape != x.shape:
                        raise ValueError("Position mismatch")
                    reads[style] = y
                a, b, d = reads.values()
                delta = np.flatnonzero((a != d) | (b != d))

                def text(w):
                    return tok.decode([int(w)])

                support = meta["dev"][i]["supports"]
                changes = [
                    dict(
                        j=int(j),
                        truth=text(x[j]),
                        old=text(a[j]),
                        fixed8=text(b[j]),
                        new=text(d[j]),
                        inside=any(lo <= j < hi for lo, hi in support),
                    )
                    for j in delta
                ]
                cases.append(
                    dict(
                        i=i,
                        version=v,
                        key=key,
                        changes=changes,
                        correct={k: int((r == x).sum()) for k, r in reads.items()},
                        fixed=int(((a != x) & (d == x)).sum()),
                        spoiled=int(((a == x) & (d != x)).sum()),
                    )
                )
            print(index + 1, len(new), round(clock() - start, 1), flush=True)
    stats = []
    w = draws(np.arange(5), 190965)
    for k in ("field", "single", "fast"):
        rows = [a for a in cases if a["key"] == k]
        values = {
            v: np.array([r["correct"][v] for r in rows]).reshape(5, 4).sum(1)
            for v in ("base", "freq8", "selected")
        }
        for source in ("base", "freq8"):
            z = w @ (values["selected"] - values[source]) / 64
            lo, hi, L, U = np.quantile(z[1:], [0.025, 0.975, 0.025 / 6, 1 - 0.025 / 6])
            stats.append(
                dict(
                    key=k,
                    comparison=source,
                    fixed_from_base=sum(r["fixed"] for r in rows),
                    spoiled_from_base=sum(r["spoiled"] for r in rows),
                    gain=z[0],
                    lo=lo,
                    hi=hi,
                    sim_lo=L,
                    sim_hi=U,
                )
            )
    save_json(
        ROOT / "modifier-changes.json", dict(stats=stats, cases=cases, elapsed_s=clock() - start)
    )


if __name__ == "__main__":
    main()
