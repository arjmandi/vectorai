"""An opt-in long disk-full tolerance on the existing local launcher."""

import importlib
import sys
from pathlib import Path

from write_retry import PROGRAMS, ROOT, local_io


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in PROGRAMS:
        raise ValueError("Unsupported runner")
    name = sys.argv.pop(1)
    sys.argv[0] = str(ROOT / (name + ".py"))
    mod = importlib.import_module(name)
    if Path(mod.__file__).resolve() != Path(sys.argv[0]):
        raise ValueError("Unexpected module origin")
    with local_io(attempts=121):
        mod.main()


if __name__ == "__main__":
    main()
