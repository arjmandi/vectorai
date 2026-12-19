"""Case-only intervention. Compare the new records and check what the reader receives."""

import hashlib
import json
from time import perf_counter as clock

from bias_collision import cases
from qa_rate import combine
from qa_write import sq
from surface_field import Field, lift
from surface_fit import CACHE, ROOT, encode, objects
from surface_grade import decoded
from surface_map import project
from surface_observe import observe
from surface_public import context, embeddings, nearest
from surface_regions import load
from surface_wire import pack, unpack

from common import digest, save_json, verify


def main():
    m, tok, p, d = objects()
    p = combine({**p, **load()})
    direct = embeddings(m)
    base = json.loads((ROOT / "bias-collision.json").read_text())
    folder = CACHE / "case"
    folder.mkdir(exist_ok=True, parents=True)
    stats = {}
    for key, s in cases():
        assert hashlib.sha256(s.encode()).hexdigest() == base[key]["source"]
        ids = encode(tok, s)
        h = context(m, direct[ids])
        start = clock()
        g, x = observe(h, m, p, d, temperature=4.0)
        setup = clock() - start
        row = stats[key] = dict(n=len(ids), energy=sq(h), source=base[key]["source"])
        for arm, r in (("row", 0), ("field", 2)):
            t = clock()
            w, rate = pack(g, x, p, 2048, r=r, mode=arm, slope=6.0)
            fit_s = setup + clock() - t
            path = folder / f"{key}-{arm}"
            path.write_bytes(w)
            sha = digest(path)
            begin = clock()
            f = Field(p, unpack(verify(path, sha).read_bytes(), p))
            y = lift(f, f.endpoint(), m)
            u, _, _ = project(y, m, p, d)
            pred = nearest(u, d)
            text = decoded(tok, pred)
            row[arm] = dict(
                sha256=sha,
                exact=int(text == s),
                top1=int((ids == pred).sum()),
                rate=rate,
                sse=sq(y - h),
                fit_s=fit_s,
                read_s=clock() - begin,
            )
        print(key, len(ids), row["field"]["top1"], row["row"]["top1"], flush=True)
    save_json(ROOT / "surface-cases.json", stats)


if __name__ == "__main__":
    main()
