"""Optional public source download for reproducing the per-head numerical checks."""

from urllib.request import urlopen

from src.matching_release import BASE, PIN, REMOTE, verified, verify


def run():
    BASE.mkdir(parents=True, exist_ok=True)
    for name in PIN:
        dest = BASE / name
        if not dest.exists():
            path = name if name == "LICENSE" else "compaction/algorithms/" + name
            with urlopen(REMOTE + path, timeout=60) as f:
                data = f.read(200000)
            verified(name, data)
            with dest.open("xb") as f:
                f.write(data)
    if not (BASE / "__init__.py").exists():
        (BASE / "__init__.py").touch(exist_ok=False)
    verify()
    print("Source and license verified")


if __name__ == "__main__":
    run()
