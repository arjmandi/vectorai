"""Download an immutable BGE checkpoint to an untracked cache. No executable model code."""

import subprocess
import sys

from src.novel_control_data import BGE, PIN, SLUG, VERSION, check, check_file


def run(which):
    check(which in ("small", "all", "verify"))
    BGE.mkdir(parents=True, exist_ok=True)
    for name in PIN:
        if which == "small" and name.endswith(".safetensors"):
            continue
        file = BGE / name
        if not file.exists():
            check(which != "verify", name)
            tmp = file.with_suffix(file.suffix + ".receiving")
            address = f"https://huggingface.co/{SLUG}/resolve/{VERSION}/{name}"
            cmd = [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--proto",
                "=https",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--output",
                str(tmp),
                address,
            ]
            subprocess.run(cmd, check=True)
            check_file(tmp, name)
            tmp.replace(file)
        check_file(file, name)
        print(name, file.stat().st_size, "verified", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
