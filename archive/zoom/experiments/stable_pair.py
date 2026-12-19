"""Resample only the eighteen paired sessions within each process, using public aggregates."""

import argparse
import csv

from src.data import RESULTS
from src.stable_pair import timings
from src.velocity_store import check_seals

from .common import write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", choices=("live", "online"))
    trial = parser.parse_args().trial
    check_seals("STABLE-PAIR-CODE", "STABLE-" + trial.upper())
    stem = "stable_" + trial + "_"

    def read(tag):
        with (RESULTS / (stem + tag + ".csv")).open() as f:
            return list(csv.DictReader(f))

    out = list(timings(read("sessions"), read("timing"), read("summary"), trial))
    write(stem + "pairs", out)
    print("verified", len(out), "contrasts on", out[0]["draw_count"], "paired resamples")


if __name__ == "__main__":
    main()
