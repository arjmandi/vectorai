"""macOS host launcher. Keep the locked reader and all byte streams unchanged.

Only the host's copying primitive for the verified, immutable, public assets
is overridden. A clone is a separate regular file, not a link. The worker
continues to start under -I with the locked command and the identical files.
"""

import os
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import qa_isolate

from common import digest, verify


def copy_public(src, dst, known):
    src, dst = Path(src), Path(dst)
    if src not in known:
        return shutil.copyfile(src, dst)
    if (
        src.name != dst.name
        or dst.is_symlink()
        or dst.exists()
        or not dst.parent.name.startswith("va-local-qa-")
        or dst.parent.parent.resolve() != Path(tempfile.gettempdir()).resolve()
        or dst.parent.is_symlink()
    ):
        raise ValueError("Unexpected destination for a public asset")
    subprocess.run(["/bin/cp", "-c", str(src), str(dst)], check=True)
    if not stat.S_ISREG(dst.lstat().st_mode) or src.samefile(dst):
        raise ValueError("Worker must receive an independent file")
    verify(dst, known[src])
    return dst


@contextmanager
def local_copies():
    if sys.platform != "darwin" or os.name != "posix":
        raise RuntimeError("Run the normal entry point on other hosts")
    known = {src: digest(src) for src in qa_isolate.assets()}
    old = qa_isolate.shutil
    try:
        # Scope the replacement to qa_isolate's parent-side implementation only.
        qa_isolate.shutil = SimpleNamespace(copyfile=lambda a, b: copy_public(a, b, known))
        print(
            "Copy-on-write, verified public files",
            len(known),
            sum(s.stat().st_size for s in known),
            flush=True,
        )
        yield
    finally:
        qa_isolate.shutil = old


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "examples", "check"):
        raise ValueError("Expected run, examples, or check")
    mode = sys.argv.pop(1)
    if mode == "run":
        from qa_run import main as launch
    elif mode == "examples":
        from panel_examples import main as launch
    else:

        def launch():
            with tempfile.TemporaryDirectory(prefix="va-local-qa-") as root:
                for s in qa_isolate.assets():
                    qa_isolate.shutil.copyfile(s, Path(root) / s.name)
            print("All local copies verified", flush=True)

    with local_copies():
        launch()


if __name__ == "__main__":
    main()
