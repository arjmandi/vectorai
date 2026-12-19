"""Independent request wrapper for the pinned Apple Silicon generation process."""

import sys

from src.cube_inputs import job

from .turn_generate import audit, run


def main(action, phase):
    name = job(phase)
    if action == "audit":
        audit(name)
    elif action == "run":
        run([name])
    else:
        raise ValueError("Check requested action")


if __name__ == "__main__":
    main(*sys.argv[1:])
