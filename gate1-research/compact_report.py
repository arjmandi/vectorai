"""Source-paired comparison to all previous direct controls, including updated log priors."""

from compact_run import PANEL
from refresh_report import ALL, collect, main

if __name__ == "__main__":
    main(PANEL, "compact", collect, ALL, 966024)
