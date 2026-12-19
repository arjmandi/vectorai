"""Read the public 2Wiki stress tests from Ho et al. without deserializing any model data."""

import hashlib
import io
import struct
import subprocess
import zipfile
import zlib
from pathlib import Path

from .data import CACHE

DIR = CACHE / "alter"
ADV = "https://dl.dropboxusercontent.com/s/dkcm3m16u13lf29/adversarial-data.zip"
DEBIAS = "https://dl.dropboxusercontent.com/s/34551va9ydr8zgf/debiased-data.zip"
TOTAL = 2079605375
START = TOTAL - 65536
TAIL = "3e095fe2ae902f93acf68443ab54efa1d3254d3574e7577b63b180b3fd3518d6"
Q_DIGEST = "2a8fa5e437a4f910181a827bbe3c4c7e8456280031a8bfa4767f2ed7a37dd8de"
FAMILIES = ("AddUnrelated", "AddRelated", "Add2", "Add2Swap")
CHANGES = tuple(f"{k}_{j}" for k in FAMILIES for j in range(1, 6))


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise OSError("Unverified file " + str(path))


def chunk(url, target, limits=None, ceiling=90_000_000):
    temp = target.with_suffix(".partial")
    cmd = ["curl", "-fsSL", "--retry", "3", "--max-filesize", str(ceiling)]
    if limits is not None:
        a, b = limits
        if not 0 <= a < b <= TOTAL:
            raise ValueError("Check file range")
        cmd.extend(["--range", f"{a}-{b - 1}"])
    subprocess.run([*cmd, "-o", str(temp), url], check=True, timeout=360)
    if limits is not None and temp.stat().st_size != b - a:
        raise OSError("Range request not honored")
    temp.replace(target)


def members(tail):
    """Match only the twenty JSON members. Offset is relative to the small directory copy."""
    if len(tail) != 65536 or hashlib.sha256(tail).hexdigest() != TAIL:
        raise OSError("Unknown release")
    with zipfile.ZipFile(io.BytesIO(tail)) as z:
        records = {t.filename: t for t in z.infolist()}
    chosen = {}
    for key in CHANGES:
        name = f"debiased-data/2wiki/dev_{key}.json"
        t = records[name]
        if (
            t.compress_type != zipfile.ZIP_DEFLATED
            or not 1 <= t.file_size <= 80_000_000
            or not 1 <= t.compress_size <= 30_000_000
        ):
            raise OSError("Unexpected archive member")
        chosen[key] = t
    return chosen


def content(entry, block):
    head = struct.unpack_from("<4s5H3I2H", block)
    base = 30 + sum(head[-2:])
    if (
        head[0] != b"PK\x03\x04"
        or head[3] != zipfile.ZIP_DEFLATED
        or block[30 : 30 + head[-2]] != entry.filename.encode()
        or base + entry.compress_size > len(block)
    ):
        raise ValueError("Invalid local ZIP header")
    dec = zlib.decompressobj(-15)
    out = dec.decompress(block[base : base + entry.compress_size], entry.file_size + 1)
    if (
        not dec.eof
        or dec.unused_data
        or dec.unconsumed_tail
        or len(out) != entry.file_size
        or zlib.crc32(out) != entry.CRC
    ):
        raise ValueError("Corrupt compressed member")
    return out


def image(name, fetch=False, home=DIR):
    if name == "adver":
        file = home / "adversarial.zip"
        if fetch and not file.exists():
            chunk(ADV, file)
        verify(file, Q_DIGEST)
        with zipfile.ZipFile(file) as z:
            return z.read("adversarial-data/2wiki/dev_adver.json")
    if name not in CHANGES:
        raise ValueError("Unknown panel")
    index = home / "partlist"
    if fetch and not index.exists():
        chunk(DEBIAS, index, (START, TOTAL), 65536)
    info = members(index.read_bytes())[name]
    dest = home / f"{name}.member"
    if fetch and not dest.exists():
        begin = info.header_offset + START
        end = min(TOTAL, begin + info.compress_size + 512)
        chunk(DEBIAS, dest, (begin, end), end - begin)
    return content(info, dest.read_bytes())


def records(name):
    if name == "clean":
        from .twowiki import rows

        return list(rows("dev"))
    import orjson

    manifest = Path(__file__).resolve().parents[1] / "results" / "alter_input.csv"
    import csv

    with manifest.open() as f:
        expected = {r["panel"]: r["sha256"] for r in csv.DictReader(f)}
    b = image(name)
    if hashlib.sha256(b).hexdigest() != expected[name]:
        raise OSError("Input mismatch")
    return orjson.loads(b)


def source(row):
    """Only these keys are available to the QA service."""
    return dict(question=row["question"], context=row["context"], supporting_facts=[])


def family(name):
    if name in CHANGES:
        return name.rsplit("_", 1)[0]
    if name in ("clean", "adver"):
        return name
    raise ValueError("Unknown panel")


def keys(name):
    if name == "all":
        return ["clean", "adver", *CHANGES]
    if name in FAMILIES:
        return [v for v in CHANGES if family(v) == name]
    family(name)
    return [name]
