"""Same program, same measurements, 12-byte header with a combined consistency check."""

from functools import partial

import compact_wire
from refresh_fit import CAP, Format, main
from refresh_fit import folder as source_dir
from refresh_fit import read_spec as get
from surface_fit import CACHE, ROOT


def header_ok(w, g, rate):
    f, method, setting = compact_wire.header(w)
    return (
        len(w) == CAP
        and method == g
        and setting is None
        and f[9] == rate["regions"]
        and f[10] == rate["signs"]
    )


SPEC = ROOT / "compact-writes.json"
FORMAT = Format(
    SPEC,
    CACHE / "compact-dev",
    compact_wire.SIZE,
    compact_wire.write,
    compact_wire.decode,
    header_ok,
    "compact-first.json",
)
folder = partial(source_dir, fmt=FORMAT)
read_spec = partial(get, fmt=FORMAT)


if __name__ == "__main__":
    main(FORMAT)
