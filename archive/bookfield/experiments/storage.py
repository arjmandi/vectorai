"""Measure book and shared costs independently. Include the same boundaries in token baselines."""

import numpy as np
import zstandard as zstd

from .common import BOOKS, OUT, TMP, token, write


def main():
    report = []
    for b in BOOKS:
        d = token(b, "ids")
        with np.load(OUT / f"{b}-exact.npz") as data:
            o = data["offsets"]
        name = OUT / f"{b}-rawzstd.npz"
        enc = zstd.ZstdCompressor(level=10).compress(d.tobytes())
        np.savez(name, offsets=o, compressed=np.frombuffer(enc, dtype="u1"))
        assert zstd.ZstdDecompressor().decompress(enc) == d.tobytes()
        for file in sorted(OUT.glob(f"{b}-*.np*")):
            report.append(
                dict(
                    scope=b,
                    item=file.name,
                    bytes=file.stat().st_size,
                    zstd_payload10=len(zstd.ZstdCompressor(level=10).compress(file.read_bytes())),
                )
            )
        teacher = TMP / f"{b}-qkv.npz"
        if teacher.exists():
            report.append(
                dict(scope=b, item=teacher.name, bytes=teacher.stat().st_size, zstd_payload10="")
            )
    for file in sorted(OUT.glob("*")):
        if file.suffix not in [".json", ".npz", ".npy"] or any(
            file.name.startswith(b + "-") for b in BOOKS
        ):
            continue
        report.append(
            dict(scope="shared", item=file.name, bytes=file.stat().st_size, zstd_payload10="")
        )
    for path in [TMP / "minilm", TMP / "qwen"]:
        if path.exists():
            report.append(
                dict(
                    scope="shared",
                    item=path.name,
                    bytes=sum(p.stat().st_size for p in path.iterdir() if p.is_file()),
                    zstd_payload10="",
                )
            )
    write("storage", report)


if __name__ == "__main__":
    main()
