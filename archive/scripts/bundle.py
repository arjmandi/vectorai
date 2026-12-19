"""Package the frozen research snapshot and verify its links and file integrity."""

import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/Vectorai-project.zip"
# The standalone numerical archive uses the pilot guide as its own README.
GUIDE = "PILOT.md" if (ROOT / "PILOT.md").is_file() else "README.md"
TOP = [
    GUIDE,
    "PROTOCOL.md",
    "DESIGN.md",
    "pyproject.toml",
    "requirements.txt",
    ".gitignore",
    "output/Vectorai.html",
    "output/Direction-field.svg",
    "output/pdf/Vectorai.pdf",
]
DIRS = ["vectorai", "scripts", "report", "tests", "data", "results"]


def check():
    for path in [ROOT / GUIDE, ROOT / "DESIGN.md", *(ROOT / "data").rglob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if not link.startswith("https://") and not (path.parent / link).exists():
                raise ValueError(f"broken relative link in {path.name}: {link}")
    data = json.loads((ROOT / "results/summary.json").read_text())
    with (ROOT / "results/rates.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 141
    for label, totals in data["groups"].items():
        prod, yr, e = label.split("/")
        sub = [
            r
            for r in rows
            if r["product"] == prod and r["tolerance"] == e and yr in (r["year"], "both")
        ]
        assert len(sub) == totals["records"]
        assert sum(int(r["prefix"]) for r in sub) == totals["prefix"]
        assert sum(int(r["best_bytes"]) for r in sub) == totals["baseline"]
        assert sum(int(r["material"]) for r in sub) == totals["material"]
    doc = PdfReader(ROOT / "output/pdf/Vectorai.pdf")
    assert len(doc.pages) == len(doc.outline) == 12
    assert len(doc.pages[-1]["/Annots"]) == 12
    for i, page in enumerate(doc.pages, 1):
        content = page.extract_text()
        assert "Vectorai" in content and len(content) > 800 and "\ufffd" not in content
        assert f"{i:02}   /   12" in content
    summary = doc.pages[8].extract_text()
    for product in ("hourly_height", "predictions"):
        for level in (10, 1, 0):
            stats = data["groups"][f"{product}/both/{level}"]
            assert f"{stats['prefix']:,}" in summary
            assert f"{stats['baseline']:,}" in summary
            assert f"{100 * stats['saving']:.2f}%" in summary
    assert "/*DATA*/" not in (ROOT / "output/Vectorai.html").read_text()


def package():
    selected = [ROOT / p for p in TOP]
    for folder in DIRS:
        selected.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")
        )
    digests = {}

    def write(z, name, data):
        info = ZipInfo("Vectorai/" + name, (2026, 12, 13, 9, 10, 0))
        info.external_attr = 0o100644 << 16
        z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)

    with ZipFile(OUT, "w") as z:
        for path in sorted(selected):
            key = path.relative_to(ROOT).as_posix()
            if key == GUIDE:
                key = "README.md"
            data = path.read_bytes()
            digests[key] = hashlib.sha256(data).hexdigest()
            write(z, key, data)
        write(z, "SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in digests.items()).encode())
    with ZipFile(OUT) as z:
        assert z.testzip() is None
        for key, digest in digests.items():
            assert hashlib.sha256(z.read("Vectorai/" + key)).hexdigest() == digest
    print(f"Verified {len(digests)} files, {OUT.stat().st_size:,} bytes in the bundle.")


if __name__ == "__main__":
    check()
    package()
