"""Equal-size contrast for the direct residual networks and all four field profiles."""

from functools import partial

from feed_wire import DIRECT, FIELDS, PROGRAMS, SIZE, decode, header, write
from refresh_fit import Format, main
from refresh_fit import folder as source_dir
from refresh_fit import read_spec as get
from surface_fit import CACHE, ROOT

CAP = 416
SPEC = ROOT / "feed-416-writes.json"


def valid(w, name, rate):
    f, g = header(w)
    return len(w) == CAP and name == g and f[9] == rate["regions"] and f[10] == rate["signs"]


FORMAT = Format(
    SPEC,
    CACHE / "feed-416",
    SIZE,
    write,
    decode,
    valid,
    "feed-416-pilot.json",
    CAP,
    PROGRAMS,
    DIRECT,
    FIELDS,
)
folder = partial(source_dir, fmt=FORMAT)
read_spec = partial(get, fmt=FORMAT)


if __name__ == "__main__":
    main(FORMAT)
