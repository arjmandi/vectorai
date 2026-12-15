"""The unchanged greedy reader and tokenizer, applied to the newly frozen inputs."""

import sys

from .turn_generate import audit, run

NAMES = ("bookpilot", "book4", "book5", "book6")

if __name__ == "__main__":
    if sys.argv[1:] == ["audit"]:
        for name in NAMES:
            audit(name)
    elif len(sys.argv) == 2 and sys.argv[1] in NAMES:
        run([sys.argv[1]])
    else:
        raise ValueError("Specify audit, bookpilot, book4, book5 or book6")
