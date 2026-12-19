"""Check fresh-process restoration against the writer for each class of record."""

import hashlib
from time import perf_counter as clock

import numpy as np
from relation_assets import shared
from relation_blocks import collection
from relation_full import restore
from relation_isolate import worker
from relation_static import STATIC, fit
from relation_write import choose, prepare
from surface_fit import ROOT
from surface_public import context, embeddings
from turn_trial import bytecheck
from turn_write import sq

from common import save_json


def main():
    m, tok, p, d, static, nets, public = shared()
    raw = collection(tok)[0]["dev"][0]
    h = context(m, embeddings(m)[raw.ids])
    out = []
    with worker(complete=True) as client:
        for cap in (2048, 1792):
            base = prepare(h, m, p, d, cap, designs=[(1, 12)])
            for name in ("field", *STATIC):
                t = clock()
                if name == "field":
                    w, fitlog = choose(h, m, p, name, base, public)
                    info = fitlog["rate"]
                else:
                    w, info = fit(h, static, nets, name, cap)
                assert len(w) == cap
                bytecheck(dict(rate=info), cap)
                target, calls, idx = restore(w, m, p, static, nets, public)
                dt = clock() - t
                result = client.ask(w, [raw.question_rows[2]["question"]])
                z = result["y"]
                assert int(result["calls"]) == calls
                np.testing.assert_array_equal(idx, result["first"])
                np.testing.assert_allclose(z, target, atol=2.0e-6, rtol=2.0e-6)
                row = dict(
                    cap=cap,
                    method=name,
                    rate=info,
                    wire=hashlib.sha256(w).hexdigest(),
                    expected=hashlib.sha256(target.tobytes()).hexdigest(),
                    restored=hashlib.sha256(z.tobytes()).hexdigest(),
                    error=float(np.max(np.abs(z - target))),
                    sse=sq(z - h),
                    calls=calls,
                    top1=int((result["ids"] == raw.ids).sum()),
                    read_s=float(result["read_s"]),
                    peak=int(result["peak"]),
                    peak_mlx=int(result["peak_mlx"]),
                    duration_s=dt,
                )
                print(
                    cap,
                    name,
                    row["top1"],
                    round(dt, 2),
                    round(row["read_s"], 2),
                    row["error"],
                    flush=True,
                )
                out.append(row)
    save_json(ROOT / "relation-restored.json", out)


if __name__ == "__main__":
    main()
