"""Extra publication costs charged in full for any architecture using these observations."""

import sys
from time import perf_counter as clock

import numpy as np

from src.bekko import Bekko
from src.clue_text import Sections, embed, query
from src.data import CACHE, OUT
from src.static_tables import normalize

from .common import write
from .transfer_fetch import HOME as BENCH
from .volume_data import full, titles

HOME = CACHE / "clues"
SAVE = OUT / "clues"
WIDTHS = (256, 1024)


def path(j, part):
    return HOME / (str(j) + "-" + str(part) + ".npz")


def table():
    return Bekko(BENCH / "bekko")


def build(part):
    HOME.mkdir(exist_ok=True)
    SAVE.mkdir(exist_ok=True)
    start = clock()
    t = table()
    opening = clock() - start
    result = []
    for j in titles(part):
        b = full(j)
        qs = b["questions"]
        s = clock()
        rows = t.tokens(b["docs"])
        tok = clock() - s
        size = sum(map(len, rows))
        meta = dict(
            book=j,
            questions=len(qs),
            paragraphs=len(rows),
            tokens=size,
            capped=sum(len(x) >= 32768 for x in rows),
            load=opening,
            tokenize=tok,
        )
        s = clock()
        cells = Sections.build(t, rows)
        a = clock()
        file = path(j, "local")
        cells.save(file)
        u = clock()
        replay = Sections.read(file)
        r = clock()
        assert np.array_equal(replay.x, cells.x)
        assert np.array_equal(replay.ptr, cells.ptr)
        result.append(
            dict(
                **meta,
                name="local",
                items=len(cells.x),
                build=a - s,
                save=u - a,
                read=r - u,
                bytes=file.stat().st_size,
            )
        )
        for width in WIDTHS:
            s = clock()
            x = embed(t, rows, width)
            a = clock()
            file = path(j, width)
            np.savez(file, x=x)
            u = clock()
            with np.load(file) as f:
                y = f["x"]
            r = clock()
            assert np.array_equal(y, x)
            result.append(
                dict(
                    **meta,
                    name=str(width),
                    items=len(x),
                    build=a - s,
                    save=u - a,
                    read=r - u,
                    bytes=file.stat().st_size,
                )
            )
            q, p = query(t, qs, width, True)
            np.savez(path(j, str(width) + "q"), q=q, parts=p)
            if width == 256:
                narrow = x
            else:
                assert np.max(abs(normalize(x[:, :256]) - narrow)) < 2e-6
        print(j, len(rows), len(cells.x), size, flush=True)
        write("clue_build_" + part, result)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        build(part)
