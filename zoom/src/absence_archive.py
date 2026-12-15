"""Small, self-contained decision records. Offsets count Unicode characters."""

import hashlib
import json
import struct
import zlib
from dataclasses import dataclass

ROLES = (
    "award received",
    "cause of death",
    "child",
    "country",
    "country of citizenship",
    "country of origin",
    "creator",
    "date of birth",
    "date of death",
    "director",
    "editor",
    "educated at",
    "employer",
    "father",
    "inception",
    "manufacturer",
    "mother",
    "occupation",
    "performer",
    "place of birth",
    "place of burial",
    "place of death",
    "publication date",
    "publisher",
    "spouse",
)
MAGIC = b"VFA\x01"
WIDTH = (len(ROLES) + 7) // 8
FRAME = struct.Struct(">II")
LIMIT = 128 << 20


def put(data, n):
    if not 0 <= n < 1 << 31:
        raise ValueError("Check offset")
    while n >= 128:
        data.append(128 | (n & 127))
        n >>= 7
    data.append(n)


def get(data, i):
    value = 0
    for bit in range(0, 35, 7):
        if i >= len(data):
            raise ValueError("Truncated address")
        b = data[i]
        value |= (b & 127) << bit
        i += 1
        if b < 128:
            if value >= 1 << 31 or (bit and b == 0):
                raise ValueError("Noncanonical offset")
            return value, i
    raise ValueError("Oversized address")


def mask(data):
    flags = int.from_bytes(data[:WIDTH], "little")
    if len(data) < WIDTH or flags >> len(ROLES):
        raise ValueError("Unknown properties")
    return flags


def record(rows):
    if len(rows) != len(ROLES):
        raise ValueError("Property count")
    result = bytearray(WIDTH)
    for j, spans in enumerate(rows):
        if spans:
            result[j // 8] |= 1 << (j % 8)
            put(result, len(spans))
            prev = 0
            for a, b in spans:
                put(result, a - prev)
                put(result, b - a - 1)
                prev = b
    return bytes(result)


def spans(data, step, n):
    count, step = get(data, step)
    if not 0 < count <= min(n, (len(data) - step) // 2):
        raise ValueError("Invalid count")
    ans = []
    end = 0
    for _ in range(count):
        gap, step = get(data, step)
        size, step = get(data, step)
        a = end + gap
        end = a + 1 + size
        if end > n:
            raise ValueError("Location outside source")
        ans.append((a, end))
    return tuple(ans), step


def unpack(data, n):
    flags = mask(data)
    step = WIDTH
    all_values = []
    for i in range(len(ROLES)):
        if flags & (1 << i):
            v, step = spans(data, step, n)
            all_values.append(v)
        else:
            all_values.append(())
    if step != len(data):
        raise ValueError("Unread bytes")
    return tuple(all_values)


def lookup(data, index, n):
    if not 0 <= index < len(ROLES):
        raise IndexError("Unknown property")
    flags = mask(data)
    if not (flags & (1 << index)):
        return ()
    skip = (flags & ((1 << index) - 1)).bit_count()
    step = WIDTH
    for _ in range(skip):
        count, step = get(data, step)
        if not 0 < count <= min(n, (len(data) - step) // 2):
            raise ValueError("Invalid count")
        for _ in range(2 * count):
            _, step = get(data, step)
    return spans(data, step, n)[0]


def render(sentence, positions):
    return " ".join(sentence[a:b] for a, b in positions), positions


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def pack(sources, rows=None):
    if rows is not None and len(rows) != len(sources):
        raise ValueError("Missing property decisions")
    a = zlib.compress(encode(sources), 6)
    b = b""
    if rows is not None:
        raw = bytearray()
        for v in rows:
            put(raw, len(v))
            raw.extend(v)
        b = zlib.compress(encode(ROLES) + b"\n" + raw, 6)
    body = MAGIC + FRAME.pack(len(a), len(b)) + a + b
    return body + hashlib.sha256(body).digest()


def inflate(data):
    z = zlib.decompressobj()
    raw = z.decompress(data, LIMIT + 1)
    if len(raw) > LIMIT or not z.eof or z.unused_data or z.unconsumed_tail:
        raise ValueError("Invalid stream")
    return raw


@dataclass
class Index:
    rows: dict

    @classmethod
    def load(cls, archive, expand=False):
        if not archive.startswith(MAGIC) or hashlib.sha256(archive[:-32]).digest() != archive[-32:]:
            raise ValueError("File checksum failed")
        first = len(MAGIC) + FRAME.size
        n, m = FRAME.unpack_from(archive, len(MAGIC))
        if not m or first + n + m + 32 != len(archive):
            raise ValueError("Missing records")
        sources = json.loads(inflate(archive[first : first + n]))
        data = inflate(archive[first + n : -32])
        h = encode(ROLES) + b"\n"
        if not data.startswith(h):
            raise ValueError("Different role alphabet")
        pos = len(h)
        items = {}
        for title, sentence in sources:
            if not isinstance(title, str) or not isinstance(sentence, str):
                raise ValueError("Invalid source")
            key = title, sentence
            if key in items:
                raise ValueError("Duplicate source")
            size, pos = get(data, pos)
            blob = data[pos : pos + size]
            pos += size
            values = unpack(blob, len(sentence))
            items[key] = values if expand else blob
        if pos != len(data):
            raise ValueError("File size mismatch")
        return cls(items)

    def answer(self, title, sentence, prop):
        i = ROLES.index(prop)
        v = self.rows[title, sentence]
        loc = lookup(v, i, len(sentence)) if isinstance(v, bytes) else v[i]
        return render(sentence, loc)
