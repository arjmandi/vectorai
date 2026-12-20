"""Optional host-only I/O tolerance for transient space errors during a single run.

The reader remains a separate unmodified Python process. No retries for model,
validation, permission or hash errors. Timing includes time blocked on writes.
"""

import errno
import importlib
import os
import sys
import time
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
PROGRAMS = ("relation_run", "counter_run", "hop_run", "scope_run", "qa_copy_on_write")
METHODS = ("mkdir", "write_bytes", "write_text", "replace")


def under(root, path):
    return Path(path).resolve().is_relative_to(root)


def protected(fn, root, delay=time.sleep, attempts=16):
    @wraps(fn)
    def call(path, *args, **kwargs):
        for i in range(attempts):
            try:
                return fn(path, *args, **kwargs)
            except OSError as exc:
                if exc.errno != errno.ENOSPC or i + 1 == attempts or not under(root, path):
                    raise
                if fn.__name__ == "replace":
                    dst = args[0] if args else kwargs["target"]
                    if not under(root, dst) or not path.is_file():
                        raise
                # Avoid further writes to the volume until the operation succeeds.
                delay(min(4, 1 + i))
        raise ValueError("Positive attempts required")

    return call


@contextmanager
def local_io(root=ROOT, delay=time.sleep, attempts=16):
    with ExitStack() as stack:
        for name in METHODS:
            stack.enter_context(
                patch.object(Path, name, protected(getattr(Path, name), root, delay, attempts))
            )
        yield


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in PROGRAMS:
        raise ValueError("Expected a supported run module")
    name = sys.argv.pop(1)
    sys.argv[0] = str(ROOT / (name + ".py"))
    mod = importlib.import_module(name)
    if os.path.realpath(mod.__file__) != sys.argv[0]:
        raise ValueError("Unexpected module origin")
    with local_io():
        mod.main()


if __name__ == "__main__":
    main()
