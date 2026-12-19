"""One source and eight independent case patterns. A reader cannot split identical inputs."""

import hashlib
from itertools import product

from bias_trial import prepare
from pier_story import HERE
from qa_encode import encode
from qa_pilot import objects
from qa_rate import combine
from qa_train import learned
from qa_write import write

from common import save_json


def cases():
    s = (HERE / "pier.txt").read_text().strip()
    for b in product((False, True), repeat=3):
        v = s
        for word, flag in zip(("paper", "covers", "soft"), b, strict=True):
            if flag:
                v = v.replace(" " + word + " ", " " + word.title() + " ", 1)
        yield "".join(str(int(f)) for f in b), v


def digest(b):
    return hashlib.sha256(b).hexdigest()


def main():
    m, reader, p, tok = objects()
    p = combine(p)
    laws = learned()
    rows = {}
    for name, s in cases():
        ids = tok.encode(s, add_special_tokens=False).ids
        h = encode(m, ids)
        base = prepare(h, reader, p, 2048)
        row = rows[name] = dict(source=digest(s.encode()), state=digest(h.tobytes()), rows=len(ids))
        for mode in ("field", "once"):
            w, stat = write(h, mode, 2048, reader, p, laws, None, base)
            row[mode] = dict(record=digest(w), size=len(w), fit_s=stat["fit_s"])
        print(
            name,
            row["state"][:8],
            row["field"]["record"][:8],
            row["once"]["record"][:8],
            flush=True,
        )
    assert len({r["source"] for r in rows.values()}) == 8
    assert len({r["state"] for r in rows.values()}) == 1
    for mode in ("field", "once"):
        assert len({r[mode]["record"] for r in rows.values()}) == 1
    save_json(HERE / "bias-collision.json", rows)


if __name__ == "__main__":
    main()
