"""Public novel evidence. Keep only the query halves and source in the production interface."""

from collections import Counter

import orjson
import pandas as pd
from rapidfuzz import fuzz, utils

from src.data import CACHE, key
from src.index import terms

from .common import write


def released():
    return pd.read_csv(CACHE / "long_context_relic_acl.csv")


def questions():
    return orjson.loads((CACHE / "relic_queries.json").read_bytes())


def gold():
    return orjson.loads((CACHE / "relic_labels.json").read_bytes())


def books():
    return orjson.loads((CACHE / "relic_sources.json").read_bytes())


def build():
    df = released()
    src = orjson.loads((CACHE / "relic_book_sentences_acl.json").read_bytes())
    all_rows = []
    all_labels = []
    audit = []
    lengths = []
    seen = set()

    def fingerprint(a, b):
        return key(" ".join(terms(a + " " + b)))

    for i, r in df.iterrows():
        code = str(r.uuid)
        a, b = r.prefix.strip(), r.suffix.strip()
        q = fingerprint(a, b)
        seen.add(q)
        s = int(r.answer_quote_idx)
        n = int(r.num_sents)
        book = r.book_title
        original = " ".join(src[book][s : s + n])
        quality = fuzz.ratio(original, r.answer_quote_text, processor=utils.default_process)
        u, k = s, n
        if quality < 95.0:
            assert i == 1 and s == 2355 and book == "the_scarlet_letter"
            u, k = 2354, 3
        match = fuzz.ratio(
            " ".join(src[book][u : u + k]), r.answer_quote_text, processor=utils.default_process
        )
        assert match > 99 and 1 <= k <= 5
        all_rows.append(dict(id=code, novel=book, before=a, after=b))
        all_labels.append(
            dict(
                id=code,
                start=s,
                length=n,
                repaired=u,
                count=k,
                quote=r.answer_quote_text,
                close=bool(r.close_reading_example),
                human=bool(r.human_eval_set),
            )
        )
        audit.append(
            dict(
                row=i,
                book=book,
                tag="test",
                digest=q,
                sentences=len(src[book]),
                length=n,
                full_match=quality,
            )
        )
    assert len(set(r["id"] for r in all_rows)) == len(df) == 292
    held = set(src)
    counts = []
    for split, limit in [("train", 12288), ("val", 2048)]:
        raw = orjson.loads((CACHE / f"relic_{split}.json").read_bytes())
        initial = len(all_rows)
        order = sorted(
            [
                (key(id_), id_, name)
                for name, v in raw.items()
                if name not in held
                for id_ in v["quotes"]
            ]
        )
        queue = []
        lost = Counter()
        for _, id_, name in order:
            d = raw[name]
            left, s, n, right = d["quotes"][id_]
            u, v = " ".join(left).strip(), " ".join(right).strip()
            if not u and not v:
                lost["empty"] += 1
                continue
            assert 0 <= s < s + n <= len(d["sentences"]) and 1 <= n <= 5
            q = fingerprint(u, v)
            if q in seen:
                lost["duplicate"] += 1
                continue
            seen.add(q)
            if name in src:
                assert name not in held
            else:
                src[name] = d["sentences"]
            idx = len(all_rows)
            slot = len(all_rows) - initial
            tag = split if slot < limit else "extra"
            if tag == "extra" and (split == "val" or slot >= limit + 24576):
                break
            queue.append(tag)
            code = f"{split}_{id_}"
            all_rows.append(dict(id=code, novel=name, before=u, after=v))
            all_labels.append(dict(id=code, start=s, length=n, repaired=s, count=n))
            audit.append(
                dict(
                    row=idx,
                    book=name,
                    tag=tag,
                    digest=q,
                    sentences=len(d["sentences"]),
                    length=n,
                    full_match="",
                )
            )
        groups = Counter(queue)
        print(
            split,
            "excluded",
            sorted(held & set(raw)),
            "dedup",
            lost,
            "selected",
            groups,
            flush=True,
        )
        counts.append(
            dict(
                panel=split,
                source_books=len(raw),
                removed_books=len(held & set(raw)),
                eligible=len(order),
                used=groups[split],
                extra=groups["extra"],
                duplicates=lost["duplicate"],
                empty=lost["empty"],
            )
        )
        del raw
    for name, v in src.items():
        lengths.append(
            dict(
                book=name,
                evaluation=int(name in held),
                sentences=len(v),
                words=sum(len(s.split()) for s in v),
            )
        )
    assert not {r["novel"] for r in all_rows[:292]} & {r["novel"] for r in all_rows[292:]}
    for r, y in zip(all_rows, all_labels, strict=True):
        assert r["id"] == y["id"]
    for k, data in [("sources", src), ("queries", all_rows), ("labels", all_labels)]:
        (CACHE / f"relic_{k}.json").write_bytes(orjson.dumps(data))
    write("relic_split", counts)
    write("relic_books", lengths)
    write("relic_inventory", audit)


if __name__ == "__main__":
    build()
