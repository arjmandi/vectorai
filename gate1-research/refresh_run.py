"""Isolated scoring using exactly the same checker as the prefix-coded records."""

from refresh_fit import PROGRAMS, SPEC, folder, read_spec
from sign_run import MODULES, Panel, main
from surface_fit import ROOT

PANEL = Panel(
    SPEC,
    ROOT / "refresh-dev",
    folder,
    read_spec,
    PROGRAMS,
    (*MODULES, "sign_refresh", "refresh_wire", "refresh_reader"),
    "refresh_reader",
)

if __name__ == "__main__":
    main(PANEL)
