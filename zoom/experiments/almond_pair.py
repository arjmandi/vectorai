"""Verify every previously published title table, then compare the four additional readers."""

import sys

import numpy as np

from src.almond_pair import TESTED, paired, split
from src.almond_panel import READERS, confirm, display, new_labels, pack
from src.almond_read import MODES
from src.data import RESULTS
from src.fennel import NAMES
from src.guten import check
from src.tarragon_stats import PANELS
from src.tulip import save
from src.velocity_store import check_seals

from .almond_decide import tag
from .almond_history import check_source, reopen, stream
from .common import write
from .fennel_choose import public


def join(part):
    a = stream(part, READERS[:2])
    b = stream(part, TESTED)
    for (title, p, x), (book, q, y) in zip(a, b, strict=True):
        check(title == book and p == q and np.array_equal(x[:4], y[:4]))
        yield title, p, np.r_[x, y[4:]]


def run(part, action):
    check(part in ("val", "eval") and action in ("export", "verify", "replay"))
    check_source(part)
    check_seals(
        "ALMOND-PAIR-CODE",
        "ALMOND-GRADE-CODE",
        *[tag(m, t) for m in MODES for t in (part + "_qa", part + "_display", "val_display")],
    )
    if action != "export":
        check_seals("ALMOND-" + part.upper() + "-JOINT")
    if part == "eval":
        check_seals("ALMOND-VAL-JOINT")
    former = reopen(part)
    confirm(former, part, READERS[:2])
    labels = new_labels(TESTED)
    info = {k: np.concatenate([former[k], v]) for k, v in labels.items()}
    y = []
    for reader in READERS:
        (selected,) = public(display(reader) + "_selection")
        y.append(NAMES.index(selected["primary"]))
    metadata = dict(**info, readers=np.array(READERS), selected=np.array(y))
    label = "almond_" + part + "_joint"
    path = RESULTS / (label + ".npz")
    if action != "replay":
        known = pack(join(part), part)
        save(path, {**metadata, **known})
    with np.load(path) as f:
        data = dict(f)
    check(all(np.array_equal(v, data[k]) for k, v in metadata.items()))
    new = split(data, former, part)
    confirm({**new, **labels}, part, TESTED)
    out = []
    for k in PANELS[part]:
        out.extend(paired(data[k], former[k], info, k, y))
        print(k, len(out), flush=True)
    if action == "export":
        write(label, out)
    check(public(label) == [{k: str(v) for k, v in row.items()} for row in out])
    print("verified", label, action, len(out))


if __name__ == "__main__":
    run(*sys.argv[1:])
