"""Run one policy in an isolated process with the two repeated-name calculations enabled."""

import argparse

from src.clerk import methods
from src.relay_service import dispatch, storage

from . import clerk_read


def run(rep, mode, cpu=False):
    with storage(clerk_read), dispatch():
        clerk_read.run(rep, mode, pilot=rep == 0, cpu=cpu)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rep", type=int)
    p.add_argument("mode", choices=tuple(methods()))
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    run(args.rep, args.mode, args.cpu)
