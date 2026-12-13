"""Package the portable study and verify every archived member against its digest."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
NAME = "Vectorai-Book-Fields"
DEST = ROOT / "output" / (NAME + ".zip")


def files():
    for part in (
        "data",
        "experiments",
        "src",
        "results",
        "publications",
        "legal",
        "tests",
        "output",
    ):
        for p in (ROOT / part).rglob("*"):
            if (
                not p.is_file()
                or p.name.startswith(".")
                or p.suffix in (".pyc", ".zip", ".part")
                or "__pycache__" in p.parts
            ):
                continue
            yield p
    for name in (
        "README.md",
        "REPRODUCE.md",
        "PROTOCOL.md",
        "THEORY.md",
        "requirements.txt",
        "pyproject.toml",
        ".gitignore",
    ):
        yield ROOT / name


def main():
    members = sorted(files())
    target = DEST.with_suffix(".part")
    signatures = {}

    def add(z, name, body):
        info = ZipInfo(NAME + "/" + name, (2026, 12, 13, 10, 0, 0))
        info.compress_type = ZIP_DEFLATED
        info.external_attr = 0o100644 << 16
        z.writestr(info, body, compresslevel=5)

    with ZipFile(target, "w") as archive:
        for path in members:
            body = path.read_bytes()
            key = path.relative_to(ROOT).as_posix()
            signatures[key] = hashlib.sha256(body).hexdigest()
            add(archive, key, body)
        manifest = "".join(f"{h}  {name}\n" for name, h in signatures.items())
        add(archive, "SHA256SUMS", manifest.encode())
    with ZipFile(target) as archive:
        assert len(archive.namelist()) == len(members) + 1
        for name, h in signatures.items():
            assert hashlib.sha256(archive.read(NAME + "/" + name)).hexdigest() == h
    target.replace(DEST)
    print(f"{len(members)} checked members, {DEST.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
