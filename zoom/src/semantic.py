"""Write a question-specific quotation field or reopen it offline using Python alone."""

import argparse
import hashlib
import json
import math
import zlib
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path

MAGIC = b"vectorai-price-1\n"


def bytes_for(item):
    return json.dumps(
        item, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


@dataclass(frozen=True)
class Site:
    book: str
    sentence: int
    words: int
    level: float
    text: str


def excerpts(sites):
    """Coalesce adjacent source sentences without stitching separate pieces together."""
    output = []
    for name, group in groupby(
        sorted(sites, key=lambda a: (a.book, a.sentence)), key=lambda a: a.book
    ):
        blocks = []
        for s in group:
            if not blocks or blocks[-1][-1].sentence + 1 != s.sentence:
                blocks.append([s])
            else:
                blocks[-1].append(s)
        for part in blocks:
            output.append(
                dict(
                    book=name,
                    start=part[0].sentence,
                    stop=part[-1].sentence + 1,
                    text=" ".join(v.text for v in part),
                    words=sum(v.words for v in part),
                )
            )
    return output


@dataclass(frozen=True)
class Memory:
    before: str
    after: str
    editions: dict
    units: tuple[Site, ...]
    presence: float

    def __post_init__(self):
        if (
            not isinstance(self.before, str)
            or not isinstance(self.after, str)
            or not (self.before or self.after)
        ):
            raise ValueError("A query is required")
        if not self.units or not 0 <= self.presence <= 1:
            raise ValueError("A nonempty candidate set with outside probability is required")
        ids = set()
        prev = math.inf
        for z in self.units:
            if (
                not isinstance(z.sentence, int)
                or z.sentence < 0
                or z.book not in self.editions
                or len(self.editions[z.book]) != 64
                or not isinstance(z.text, str)
                or len(z.text.split()) != z.words
                or not isinstance(z.words, int)
                or z.words < 1
                or not math.isfinite(z.level)
                or z.level < 0.0
                or z.level > prev
                or (z.book, z.sentence) in ids
            ):
                raise ValueError("Invalid source unit or ordering")
            ids.add((z.book, z.sentence))
            prev = z.level
        if not math.isclose(
            math.fsum(s.level * s.words for s in self.units), self.presence, abs_tol=1.0e-8
        ):
            raise ValueError("Price integral disagrees with source hypotheses")

    @classmethod
    def from_collection(cls, collection, before, after):
        from .letter_levels import Layout

        books = collection.lib.texts
        a = collection.reader.estimate(collection.lib, collection.attrs, [(before, after)])
        entry = Layout.from_windows(a.centers, a.posterior)
        lens = collection.attrs[:, 0].astype(int).clip(1)
        level, _ = entry.fit(lens)
        witness = entry.verify(level, lens)
        if witness[0, 1] > 1.0e-8:
            raise ArithmeticError("Field audit failed")
        names = collection.lib.names
        bounds = collection.lib.bounds
        rows = []
        for i, k in enumerate(entry.ids):
            j = int(bounds[1:].searchsorted(k, side="right"))
            index = int(k - bounds[j])
            text = books[names[j]][index]
            rows.append(
                Site(names[j], index, int(lens[k]), float(level[i] * a.likelihood[0]), text)
            )
        hashes = {t: hashlib.sha256(bytes_for(v)).hexdigest() for t, v in books.items()}
        return cls(
            before,
            after,
            hashes,
            tuple(sorted(rows, key=lambda x: -x.level)),
            float(a.likelihood[0]),
        )

    def save(self, path):
        payload = bytes_for(asdict(self))
        Path(path).write_bytes(MAGIC + hashlib.sha256(payload).digest() + zlib.compress(payload, 9))

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        if not raw.startswith(MAGIC):
            raise ValueError("Unknown format")
        try:
            payload = zlib.decompress(raw[len(MAGIC) + 32 :])
        except zlib.error as err:
            raise ValueError("Unreadable field") from err
        if hashlib.sha256(payload).digest() != raw[len(MAGIC) : len(MAGIC) + 32]:
            raise ValueError("Field checksum failed")
        fields = json.loads(payload)
        fields["units"] = tuple(Site(**v) for v in fields["units"])
        return cls(**fields)

    def verify(self, books):
        for name, digest in self.editions.items():
            if name not in books or hashlib.sha256(bytes_for(books[name])).hexdigest() != digest:
                raise ValueError("Source edition changed")
        for z in self.units:
            if books[z.book][z.sentence] != z.text:
                raise ValueError("Source quotation changed")
        return len(self.units)

    def view(self, *, words=None, price=None):
        if (words is None) == (price is None):
            raise ValueError("Choose a word cap or a price")
        if words is not None and (not isinstance(words, int) or words < 0):
            raise ValueError("Invalid word budget")
        if price is not None and (not math.isfinite(price) or price < 0):
            raise ValueError("Invalid price")
        used = k = 0
        for item in self.units:
            if (words is not None and used + item.words > words) or (
                price is not None and item.level < price
            ):
                break
            used += item.words
            k += 1
        high = math.fsum(u.level * u.words for u in self.units[:k])
        low = high
        partial = k > 0 and k < len(self.units) and self.units[k].level == self.units[k - 1].level
        if partial:
            low = math.fsum(
                u.level * u.words for u in self.units[:k] if u.level > self.units[k].level
            )
        bound = high
        if words is not None and k < len(self.units):
            bound += self.units[k].level * (words - used)
        items = excerpts(self.units[:k])
        return dict(
            words=used,
            sites=k,
            partial_tie=partial,
            estimated_reward_bounds=[low, high],
            optimum_upper_bound=bound,
            possible_miss=1 - self.presence,
            next_words=(used + self.units[k].words if k < len(self.units) else None),
            fragments=items,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    for act in ["build", "open", "verify"]:
        sub = cmd.add_parser(act)
        sub.add_argument("file", type=Path)
        if act in ("build", "verify"):
            sub.add_argument("--books", type=Path)
        if act == "build":
            sub.add_argument("--before")
            sub.add_argument("--after")
        if act == "open":
            g = sub.add_mutually_exclusive_group(required=True)
            g.add_argument("--words", type=int, nargs="+")
            g.add_argument("--price", type=float, nargs="+")
    a = parser.parse_args()
    if a.action == "open":
        x = Memory.load(a.file)
        controls = [dict(words=w) for w in a.words] if a.words else [dict(price=v) for v in a.price]
        answer = dict(
            before=x.before,
            after=x.after,
            editions=x.editions,
            source_units=len(x.units),
            coordinates="Sentence addresses start at zero and stop just before the end index.",
            views=[dict(request=c, **x.view(**c)) for c in controls],
        )
    else:
        from .novel import AFTER, BEFORE, editions

        books = json.loads(a.books.read_bytes()) if a.books else editions()
        if a.action == "verify":
            x = Memory.load(a.file)
        else:
            from .collection import Collection

            before, after = a.before, a.after
            if not before and not after:
                if a.books:
                    parser.error("Supply quotation context")
                before, after = BEFORE, AFTER
            x = Memory.from_collection(Collection(books), before or "", after or "")
            x.save(a.file)
            x = Memory.load(a.file)
        answer = dict(sites=x.verify(books), bytes=a.file.stat().st_size, books=list(books))
    print(json.dumps(answer, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
