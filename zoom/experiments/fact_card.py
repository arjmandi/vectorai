"""Compile original fictional material to a portable peak reader and inspect hard cases."""

import sys

from src.data import ROOT
from src.fact_cache import decode
from src.fact_card import read
from src.fact_codec import RELATIONS
from src.fact_compact import Book, key
from src.fact_compact import write as archive
from src.fact_live import Config
from src.fact_read import Request

from .common import write
from .fact_fixtures import CASES
from .fact_session import assets
from .fact_targets import CHEAP

OUT = ROOT / "output" / "credits.vfi"


def targets(lines, witness):
    if witness is None:
        return ()
    if isinstance(witness[0], int):
        witness = (witness,)
    values = []
    for j, quote, order in witness:
        x = -1
        for _ in range(order):
            x = lines[j].index(quote, x + 1)
        values.append((j, x, x + len(quote), quote))
    return tuple(values)


def encode():
    obj, _ = assets("apr", Config(CHEAP, "source"))
    parts = [
        Request(t, lines, role, key(t, lines), False, (), 0, 0, 0) for _, t, lines, role, _ in CASES
    ]
    obj.writer.write(parts)
    index = obj.writer.index
    data = sorted((a.h, a.name, a.lines, index[a.h]) for a in parts)
    print(archive(OUT, data, RELATIONS, "mixed", 8, CHEAP))
    with Book(OUT) as b:
        for article in parts:
            v = b.locate(article.h)
            assert all(
                v.quote(i) == decode(x, article.lines) for i, x in enumerate(index[article.h])
            )


def check():
    rows = []
    with Book(OUT) as b:
        assert b.n == len(CASES)
        for case, t, lines, role, witness in CASES:
            h = key(t, lines)
            item = b.locate(h)
            assert t == item.title and lines == item.lines
            targets_ = targets(lines, witness)
            options = read(item, b.roles, role)
            print(case, [v[-1] if v else "-" for v in options])
            for method, v in zip(("model", "pattern", "both"), options, strict=True):
                complete = (v,) == targets_ if v else not targets_
                rows.append(
                    dict(
                        case=case,
                        title=t,
                        digest=h,
                        role=role,
                        method=method,
                        targets=len(targets_),
                        offered=int(v is not None),
                        matches=int(v in targets_),
                        exact=int(complete),
                        answer=v[-1] if v else "",
                        line=v[0] if v else "",
                        left=v[1] if v else "",
                        right=v[2] if v else "",
                    )
                )
    write("fact_fixture", rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        encode()
    check()
