"""Repeat the fixed-format sign test with 160 extra bits available for the interval."""

from compact_fit import SPEC, folder, read_spec
from refresh_fit import PROGRAMS
from refresh_run import PANEL as OLD
from sign_run import Panel, main
from surface_fit import ROOT

PANEL = Panel(
    SPEC,
    ROOT / "compact-dev",
    folder,
    read_spec,
    PROGRAMS,
    (*OLD.modules, "compact_wire", "compact_reader"),
    "compact_reader",
)


if __name__ == "__main__":
    main(PANEL)
