"""A small side file for a text-only VFI. Compatible readers need no ML runtime."""

import hashlib
import json
import unicodedata
import zlib
from bisect import bisect_left
from dataclasses import replace
from pathlib import Path

from .fact_compact import LIMIT, U32, U64, Book, pack, read
from .fact_symbols import Codec

MAGIC = b"VFS\x01"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, text, data, codec, width=64):
    if not 1 <= width <= 256:
        raise ValueError("Check packing width")
    with Book(text) as b:
        if b.mode != "text" or codec.k != len(b.roles) or len(data) != b.n:
            raise ValueError("Incompatible text book")
    n = len(data)
    blocks = (n + width - 1) // width
    header = pack(
        dict(
            sha=digest(text),
            width=width,
            mode=codec.mode,
            n=n,
            unicode=unicodedata.unidata_version if codec.mode in ("word", "gamma") else None,
        )
    )
    base = 4 + 8 + len(header) + len(codec.model) + 8 * (blocks + 1) + 32
    offsets = [base]
    with Path(path).open("wb") as file:
        file.seek(base)
        for i in range(0, n, width):
            raw = bytearray()
            for payload in data[i : i + width]:
                if len(payload) > 65535:
                    raise ValueError("Too many bytes for a single record")
                if codec.mode != "raw":
                    if len(payload) >= 255:
                        raw.extend(bytes([255]) + len(payload).to_bytes(2, "big"))
                    else:
                        raw.append(len(payload))
                raw.extend(payload)
            body = zlib.compress(raw, 5)
            if len(body) > LIMIT:
                raise ValueError("Block too large")
            file.write(body)
            offsets.append(file.tell())
        index = (
            U32.pack(len(header))
            + header
            + U32.pack(len(codec.model))
            + codec.model
            + b"".join(U64.pack(v) for v in offsets)
        )
        file.seek(0)
        file.write(MAGIC + index + hashlib.sha256(index).digest())
        if file.tell() != base:
            raise ValueError("Check payload offset")
    return dict(model=len(codec.model), header=base, total=offsets[-1], blocks=blocks)


class Side:
    def __init__(self, path, text):
        self.book = Book(text)
        try:
            self.file = Path(path).open("rb")
            try:
                self._open(text)
            except BaseException:
                self.file.close()
                raise
        except BaseException:
            self.book.file.close()
            raise

    def _open(self, text):
        f = self.file
        if read(f, 4) != MAGIC or self.book.mode != "text":
            raise ValueError("Expected text and location side file")
        header = read(f, U32.unpack(read(f, 4))[0])
        model = read(f, U32.unpack(read(f, 4))[0])
        meta = json.loads(header)
        width = meta["width"]
        if not 1 <= width <= 256:
            raise ValueError("Check block size")
        n = meta["n"]
        if n != self.book.n or meta["sha"] != digest(text):
            raise ValueError("Different text edition")
        if meta["unicode"] and meta["unicode"] != unicodedata.unidata_version:
            raise ValueError("Incompatible Unicode tables")
        self.codec = Codec(meta["mode"], len(self.book.roles), model)
        self.width = width
        blocks = (n + width - 1) // width
        table = read(f, 8 * (blocks + 1))
        index = U32.pack(len(header)) + header + U32.pack(len(model)) + model + table
        if hashlib.sha256(index).digest() != read(f, 32):
            raise ValueError("Bad header or index")
        self.offsets = [x for (x,) in U64.iter_unpack(table)]
        if f.tell() != self.offsets[0] or f.seek(0, 2) != self.offsets[-1]:
            raise ValueError("Wrong length")
        if any(a >= b for a, b in zip(self.offsets, self.offsets[1:], strict=False)):
            raise ValueError("Misordered blocks")
        self.current = -1
        self.opened = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.book.file.close()
        self.file.close()

    def block(self, i):
        a, b = self.offsets[i : i + 2]
        self.file.seek(a)
        dec = zlib.decompressobj()
        try:
            data = dec.decompress(read(self.file, b - a), LIMIT + 1)
        except zlib.error as exc:
            raise ValueError("Invalid data") from exc
        if len(data) > LIMIT or not dec.eof or dec.unused_data:
            raise ValueError("Bad block")
        positions = []
        p = 0
        for _ in range(min(self.width, self.book.n - i * self.width)):
            if self.codec.mode == "raw":
                n = 8 * self.codec.k
            else:
                if p >= len(data):
                    raise ValueError("Truncated entry")
                n = data[p]
                p += 1
                if n == 255:
                    n = int.from_bytes(data[p : p + 2], "big")
                    p += 2
                    if n < 255:
                        raise ValueError("Check extended entry")
            positions.append((p, p + n))
            p += n
        if p != len(data):
            raise ValueError("Inconsistent lengths")
        self.current = i
        self.opened += 1
        self.data = data
        self.positions = positions

    def at(self, i):
        doc = self.book.at(i)
        j, v = divmod(i, self.width)
        if self.current != j:
            self.block(j)
        a, b = self.positions[v]
        return replace(doc, addresses=self.codec.decode(doc, self.data[a:b]))

    def locate(self, h):
        x = bytes.fromhex(h)
        i = bisect_left(self.book.ids, x)
        if i >= self.book.n or self.book.ids[i] != x:
            raise KeyError("Unknown source")
        return self.at(i)
