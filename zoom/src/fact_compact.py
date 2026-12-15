"""Peak-only source books. Decoding uses only the Python standard library."""

import argparse
import hashlib
import json
import struct
import zlib
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import isqrt
from pathlib import Path

MAGIC = b"VFI\x01"
FORMATS = ("text", "raw", "axis", "mixed")
U32 = struct.Struct(">I")
U64 = struct.Struct(">Q")
LIMIT = 64 << 20


def pack(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode()


def key(t, lines):
    digest = hashlib.sha256()
    for entry in (t, *lines):
        x = entry.encode()
        digest.update(U32.pack(len(x)))
        digest.update(x)
    return digest.hexdigest()


def count(n):
    return n * (n + 1) // 2


class Alphabet:
    def __init__(self, lines):
        self.lines = lines
        self.prefix = [0]
        for s in lines:
            self.prefix.append(self.prefix[-1] + count(len(s)))
        self.base = self.prefix[-1] + 1

    def rank(self, j, x, y):
        if not (0 <= j < len(self.lines) and 0 <= x < y <= len(self.lines[j])):
            raise ValueError("Invalid address")
        n = len(self.lines[j])
        return self.prefix[j] + count(n) - count(n - x) + y - x

    def unrank(self, index):
        if not 0 <= index < self.base:
            raise ValueError("Invalid rank")
        if not index:
            return None
        i = bisect_right(self.prefix, index - 1) - 1
        n = len(self.lines[i])
        z = self.prefix[i + 1] - index
        remaining = (isqrt(8 * z + 1) + 1) // 2
        x = n - remaining
        y = x + count(remaining) - z
        return i, x, y

    def bits(self, mode, k):
        if mode == "text":
            return 0
        if mode == "raw":
            return 64 * k
        if mode == "mixed":
            return (self.base**k - 1).bit_length()
        if mode == "axis":
            return (self.base - 1).bit_length() * k
        raise ValueError("Check encoding")

    def width(self, mode, k):
        return (self.bits(mode, k) + 7) // 8

    def encode(self, mode, values):
        k = len(values)
        if mode == "text":
            return b""
        if mode == "raw":
            return b"".join(U64.pack(int(t)) for t in values)
        unit = self.base if mode == "mixed" else 1 << (self.base - 1).bit_length()
        v = 0
        for address in reversed(values):
            raw = int(address)
            j = (raw >> 48) - 1
            x = (raw >> 24) & 0xFFFFFF
            y = raw & 0xFFFFFF
            digit = self.rank(j, x, y) if raw else 0
            v = unit * v + digit
        return v.to_bytes(self.width(mode, k), "little")

    def decode(self, mode, blob, k):
        if len(blob) != self.width(mode, k):
            raise ValueError("Mismatched field length")
        if mode == "text":
            return ()
        if mode == "raw":
            result = []
            for (v,) in U64.iter_unpack(blob):
                args = ((v >> 48) - 1, (v >> 24) & 0xFFFFFF, v & 0xFFFFFF)
                if v:
                    self.rank(*args)
                result.append(args if v else None)
            return tuple(result)
        unit = self.base if mode == "mixed" else 1 << (self.base - 1).bit_length()
        v = int.from_bytes(blob, "little")
        items = []
        for _ in range(k):
            v, x = divmod(v, unit)
            items.append(self.unrank(x))
        if v:
            raise ValueError("Unexpected high bits")
        return tuple(items)


@dataclass(frozen=True)
class Record:
    title: str
    lines: tuple
    addresses: tuple

    def quote(self, slot):
        if not self.addresses:
            raise ValueError("Text only")
        if not 0 <= slot < len(self.addresses):
            raise IndexError("Check role")
        location = self.addresses[slot]
        if location is None:
            return None
        i, x, y = location
        return i, x, y, self.lines[i][x:y]


def write(dest, source, roles, mode, size, writer):
    """Source is sorted by full article digest. Keep the directory before the records."""
    path = Path(dest)
    n = len(source)
    if (
        mode not in FORMATS
        or not 1 <= size <= 1024
        or not n
        or not 1 <= len(roles) <= 1024
        or len(set(roles)) != len(roles)
    ):
        raise ValueError("Check peak book parameters")
    ids = tuple(v[0] for v in source)
    if len(set(ids)) != n or tuple(sorted(ids)) != ids:
        raise ValueError("Check order or duplicate identity")
    header = pack(dict(n=n, size=size, writer=writer, roles=roles, mode=mode))
    directory = b"".join(bytes.fromhex(h) for h in ids)
    if len(directory) > LIMIT or len(header) > LIMIT:
        raise ValueError("Check header size")
    num = (n + size - 1) // size
    base = len(MAGIC) + 4 + len(header) + len(directory) + 8 * (num + 1) + 32
    offsets = [base]
    bits = raw = code = 0
    with path.open("wb") as file:
        file.seek(base)
        for start in range(0, n, size):
            group = source[start : start + size]
            payload = pack([(t, lines) for _, t, lines, _ in group])
            data = bytearray(U32.pack(len(payload)))
            data.extend(payload)
            for h, t, lines, v in group:
                if key(t, lines) != h or len(v) != len(roles):
                    raise ValueError("Incompatible input")
                alphabet = Alphabet(lines)
                block = alphabet.encode(mode, v)
                data.extend(block)
                code += len(block)
                bits += alphabet.bits(mode, len(v))
            raw += len(data)
            if len(data) > LIMIT:
                raise ValueError("Reduce block size")
            compressed = zlib.compress(data, 5)
            if len(compressed) > LIMIT:
                raise ValueError("Reduce block size")
            file.write(compressed)
            offsets.append(file.tell())
        index = header + directory + b"".join(U64.pack(x) for x in offsets)
        file.seek(0)
        file.write(MAGIC + U32.pack(len(header)) + index + hashlib.sha256(index).digest())
        if file.tell() != base:
            raise ValueError("Check directory length")
    return dict(
        records=n,
        mode=mode,
        block_size=size,
        code_bits=bits,
        code_bytes=code,
        payload=raw,
        header=base,
        blocks=num,
        stored=path.stat().st_size,
    )


def read(file, n):
    if n < 0 or n > LIMIT:
        raise ValueError("Invalid block length")
    data = file.read(n)
    if len(data) != n:
        raise ValueError("Truncated file")
    return data


class Book:
    """Open one block at a time and verify source identity before returning a quotation."""

    def __init__(self, path):
        self.file = Path(path).open("rb")
        try:
            self._open()
        except BaseException:
            self.file.close()
            raise

    def _open(self):
        f = self.file
        if read(f, len(MAGIC)) != MAGIC:
            raise ValueError("Unknown format")
        header = read(f, U32.unpack(read(f, 4))[0])
        meta = json.loads(header)
        self.n, self.size = meta["n"], meta["size"]
        self.roles = tuple(meta["roles"])
        self.mode = meta["mode"]
        self.writer = meta["writer"]
        if self.mode not in FORMATS or not 1 <= self.n <= LIMIT // 32 or not 1 <= self.size <= 1024:
            raise ValueError("Invalid file dimensions")
        if not 1 <= len(self.roles) <= 1024 or len(set(self.roles)) != len(self.roles):
            raise ValueError("Check role dictionary")
        directory = read(f, 32 * self.n)
        num = (self.n + self.size - 1) // self.size
        raw = read(f, 8 * (num + 1))
        if hashlib.sha256(header + directory + raw).digest() != read(f, 32):
            raise ValueError("Invalid directory")
        self.ids = tuple(directory[i : i + 32] for i in range(0, len(directory), 32))
        self.offsets = tuple(x for (x,) in U64.iter_unpack(raw))
        if self.offsets[0] != f.tell() or self.offsets[-1] != f.seek(0, 2):
            raise ValueError("File length mismatch")
        if any(a >= b for a, b in zip(self.offsets, self.offsets[1:], strict=False)):
            raise ValueError("Check block offsets")
        if any(a >= b for a, b in zip(self.ids, self.ids[1:], strict=False)):
            raise ValueError("Check article order")
        self.pages = 0
        self.current = -1
        self.data = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.file.close()

    def block(self, j):
        a, b = self.offsets[j : j + 2]
        self.file.seek(a)
        decompress = zlib.decompressobj()
        try:
            blob = decompress.decompress(read(self.file, b - a), LIMIT + 1)
        except zlib.error as exc:
            raise ValueError("Damaged block") from exc
        if not decompress.eof or decompress.unused_data or len(blob) > LIMIT or len(blob) < 4:
            raise ValueError("Invalid block")
        stop = 4 + U32.unpack_from(blob)[0]
        rows = json.loads(blob[4:stop])
        if len(rows) != min(self.size, self.n - j * self.size):
            raise ValueError("Missing article")
        data = []
        for i, (t, lines) in enumerate(rows):
            if key(t, lines) != self.ids[j * self.size + i].hex():
                raise ValueError("Article differs from directory")
            alphabet = Alphabet(lines)
            width = alphabet.width(self.mode, len(self.roles))
            data.append((t, alphabet, blob[stop : stop + width]))
            stop += width
        if stop != len(blob):
            raise ValueError("Wrong block width")
        self.pages += 1
        self.current = j
        self.data = data

    def at(self, i):
        if not 0 <= i < self.n:
            raise IndexError("Unknown article")
        j, x = divmod(i, self.size)
        if j != self.current:
            self.block(j)
        title, alpha, blob = self.data[x]
        return Record(title, tuple(alpha.lines), alpha.decode(self.mode, blob, len(self.roles)))

    def locate(self, identity):
        needle = bytes.fromhex(identity)
        k = bisect_left(self.ids, needle)
        if k >= self.n or self.ids[k] != needle:
            raise KeyError("Unknown source")
        return self.at(k)

    def titles(self):
        for i, h in enumerate(self.ids):
            j, x = divmod(i, self.size)
            if self.current != j:
                self.block(j)
            yield self.data[x][0], h.hex()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("action", choices=("info", "titles", "open"))
    parser.add_argument("identity", nargs="?")
    parser.add_argument("role", nargs="?")
    parser.add_argument("--view", choices=("phrase", "sentence", "source"), default="phrase")
    args = parser.parse_args()
    with Book(args.archive) as b:
        if args.action == "info":
            print(b.n, "articles", b.mode, b.writer)
            print("Supported roles", ", ".join(b.roles))
            return
        if args.action == "titles":
            for t, h in b.titles():
                print(h, t)
            return
        if args.role not in b.roles or not args.identity:
            parser.error("Provide a title or digest and a supported role from info")
        ids = (
            [h for t, h in b.titles() if t == args.identity]
            if len(args.identity) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in args.identity)
            else [args.identity]
        )
        if len(ids) != 1:
            parser.error("Provide the unique digest from titles")
        doc = b.locate(ids[0])
        quote = doc.quote(b.roles.index(args.role))
        print("Unverified model proposal. A source may lack the requested property.")
        if quote is not None:
            j, x, y, v = quote
            print(doc.title, "/", args.role, "/", v)
            print("Source sentence", j + 1, "· character interval", f"[{x}, {y})")
            if args.view == "sentence":
                print(doc.lines[j])
        else:
            print("No candidate")
        if args.view == "source":
            print(*doc.lines, sep="\n")


if __name__ == "__main__":
    main()
