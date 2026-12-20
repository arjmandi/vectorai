"""The optional host retry policy for publication of follow-up diagnostics."""

import runpy
import sys

from write_retry import ROOT, local_io

FOLLOWUPS = (
    "counter_cross",
    "counter_cross_report",
    "counter_lift",
    "counter_lift_report",
    "feed_fit",
    "feed_run",
    "feed_results",
    "relation_errors",
    "relation_changes",
)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in FOLLOWUPS:
        raise ValueError("Unsupported post-study runner")
    path = ROOT / (sys.argv.pop(1) + ".py")
    if path.resolve() != path or not path.is_file():
        raise ValueError("Not a local research module")
    sys.argv[0] = str(path)
    with local_io(attempts=121):
        runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
