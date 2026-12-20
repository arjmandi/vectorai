"""Apply the same two question heads and the same isolated grade to all 29 methods."""

from feed_fit import PROGRAMS, SPEC, folder, read_spec
from feed_verify import MODULES
from sign_run import Panel, main
from surface_fit import ROOT

PANEL = Panel(
    SPEC,
    ROOT / "feed-416",
    folder,
    read_spec,
    PROGRAMS,
    (*MODULES, "feed_questions"),
    "feed_questions",
)


if __name__ == "__main__":
    main(PANEL)
