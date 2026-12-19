"""Pack only chapter scales, optionally with a map of spelling equivalence classes."""

import hashlib
import math
import struct
import zlib
from collections import Counter, defaultdict

from .catalog import bind, surfaces

MAGIC = b"VAI-IX2\n"
HEADER = struct.Struct(">BBdd")


def merged(words):
    """For each distinct source form, write a backward offset to the first form of its class."""
    roles = {s: (k, stop) for k, stop, forms, locs in words for s in forms}
    first = {}
    payload = bytearray()
    for i, spelling in enumerate(sorted(roles)):
        k, skip = roles[spelling]
        value = (i - first.setdefault(k, i)) * 2 + int(skip)
        while value >= 128:
            payload.append((value & 127) | 128)
            value >>= 7
        payload.append(value)
    return zlib.compress(bytes(payload), 9)


def restore(payload, vocabulary):
    forms = sorted(vocabulary)
    try:
        stream = zlib.decompressobj()
        data = stream.decompress(payload, 6 * len(forms) + 1)
        if not stream.eof or stream.unused_data or stream.unconsumed_tail:
            raise ValueError("Invalid vocabulary map")
    except zlib.error as err:
        raise ValueError("Corrupt vocabulary map") from err
    groups = {}
    stop = set()
    ptr = 0
    for i, s in enumerate(forms):
        value = shift = 0
        while True:
            if ptr >= len(data) or shift >= 35:
                raise ValueError("Truncated or oversized vocabulary entry")
            code = data[ptr]
            ptr += 1
            value |= (code & 127) << shift
            if code < 128:
                break
            shift += 7
        h = i - (value >> 1)
        if h < 0 or (h < i and groups[forms[h]] != forms[h]):
            raise ValueError("Invalid root pointer")
        k = forms[h]
        groups[s] = k
        if h < i and bool(value & 1) != (k in stop):
            raise ValueError("Misaligned vocabulary flags")
        if value & 1:
            stop.add(k)
    if ptr != len(data):
        raise ValueError("Trailing entries in the vocabulary")
    return groups, stop


def quantize(scale, bits):
    if (
        type(bits) is not int
        or not 1 <= bits <= 16
        or not scale
        or not all(math.isfinite(x) and x > 0 for x in scale)
    ):
        raise ValueError("Expected finite positive scales and 1 to 16 bits")
    a = list(map(math.log, scale))
    lo = min(a)
    step = max((max(a) - lo) / (2**bits - 1), 1.0e-15)
    values = bytearray()
    word = used = 0
    for v in a:
        rank = round((v - lo) / step)
        word |= rank << used
        used += bits
        while used >= 8:
            values.append(word & 255)
            word >>= 8
            used -= 8
    if used:
        values.append(word)
    return lo, step, bytes(values)


def recover(payload, n, bits, lo, step):
    if (
        not 1 <= bits <= 16
        or len(payload) != (n * bits + 7) // 8
        or n <= 0
        or not math.isfinite(lo + step)
        or step <= 0
        or lo < -710
        or lo + step * ((1 << bits) - 1) > 709
    ):
        raise ValueError("Check scales and payload")
    result = []
    word = used = ptr = 0
    for _ in range(n):
        while used < bits:
            word |= payload[ptr] << used
            ptr += 1
            used += 8
        result.append(math.exp(lo + (word & ((1 << bits) - 1)) * step))
        word >>= bits
        used -= bits
    if word:
        raise ValueError("Nonzero padding")
    return result


def pack_small(book, state, offline=True, bits=10):
    key = bind(book)
    if key != state["bound"]:
        raise ValueError("Different edition or layout")
    scale = state["scale"]
    assigned = [s[-1] for s in book.sections]
    active = [v > 0 for v in scale]
    if len(active) != len(assigned) or (not all(active) and active != assigned):
        raise ValueError("Unsupported subset of chapters")
    flags = int(offline) + 2 * int(not all(active))
    lo, step, values = quantize([v for v in scale if v > 0], bits)
    payload = HEADER.pack(bits, flags, lo, step) + values
    if offline:
        payload += merged(state["words"])
    return MAGIC + hashlib.sha256(bytes.fromhex(key) + payload).digest() + payload


def unpack_small(book, blob):
    key = bind(book)
    i = len(MAGIC)
    payload = blob[i + 32 :]
    if (
        not blob.startswith(MAGIC)
        or len(payload) < HEADER.size
        or hashlib.sha256(bytes.fromhex(key) + payload).digest() != blob[i : i + 32]
    ):
        raise ValueError("Corrupt index or incompatible edition")
    bits, flags, lo, step = HEADER.unpack_from(payload)
    if flags > 3:
        raise ValueError("Unknown format option")
    active = [s[-1] or not (flags & 2) for s in book.sections]
    count = sum(active)
    cut = HEADER.size + (count * bits + 7) // 8
    values = iter(recover(payload[HEADER.size : cut], count, bits, lo, step))
    scale = [next(values) if ok else 0.0 for ok in active]
    units = {}
    for use, (a, b) in zip(active, book.bounds[1:], strict=True):
        if use:
            for j in range(a, b):
                begin, end = book.spans[j]
                units[j] = Counter(surfaces(book.text[begin:end]))
    vocab = {w for a in units.values() for w in a}
    if flags & 1:
        aliases, stop = restore(payload[cut:], vocab)
    else:
        if len(payload) != cut:
            raise ValueError("Unexpected data")
        from .corroborate import stem
        from .story_signals import STOP

        aliases = {s: stem(s) for s in vocab}
        stop = {aliases[s] for s in vocab if s in STOP}
    locations = defaultdict(list)
    forms = defaultdict(list)
    for s, k in aliases.items():
        forms[k].append(s)
    for j, cnt in units.items():
        hist = Counter()
        for s, f in cnt.items():
            hist[aliases[s]] += f
        for k, r in hist.items():
            locations[k].append([j, r])
    rows = [[key, key in stop, sorted(forms[key]), locations[key]] for key in sorted(forms)]
    return dict(bound=key, scale=scale, words=rows, offline=bool(flags & 1), step=step, bits=bits)
