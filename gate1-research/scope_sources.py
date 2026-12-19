"""Two by two interventions on a left anchor and a polarity marker in web excerpts."""

import hashlib
import json
from collections import Counter

import numpy as np
from scope_census import prospective
from scope_inventory import SHA, records
from surface_fit import ROOT, checked, encode, parts
from surface_grade import decoded

from common import save_json

LENGTH = 320
VERSIONS = ("original", "anchors", "markers", "both")
SPEC = ROOT / "scope-split.json"


def text_key(s):
    return hashlib.sha256(s.encode()).hexdigest()


def locate(tok, text, enc, group, name):
    start, stop = group.span(name)
    if start == 0 or text[start - 1] != " ":
        return None
    ids = tok.encode(" " + text[start:stop], add_special_tokens=False).ids
    j = next((k for k, (a, b) in enumerate(enc.offsets) if a == start - 1), None)
    if j is None or list(enc.ids[j : j + len(ids)]) != ids:
        return None
    return (j, j + len(ids))


def swap(z, spans):
    (a, b), (c, d) = spans
    if b - a != d - c or min(b, d) > max(a, c) or min(a, c) < 0 or max(b, d) > len(z):
        raise ValueError("Invalid transposition")
    z[a:b], z[c:d] = z[c:d].copy(), z[a:b].copy()


def generate(tok, text, enc, matches):
    fields = {
        name: [locate(tok, text, enc, m, name) for m in matches]
        for name in ("subject", "aux", "adv", "next")
    }
    if not all(all(x is not None for x in sites) for sites in fields.values()):
        return "word_boundary"
    for name in ("subject", "adv"):
        left, right = fields[name]
        if left[1] - left[0] != right[1] - right[0]:
            return "unequal_length"
    lo = min(x[0] for x in fields["subject"])
    hi = max(x[1] for x in fields["next"])
    if hi - lo + 16 > LENGTH or len(enc.ids) < LENGTH:
        return "width"
    start = max(0, min((lo + hi - LENGTH) // 2, len(enc.ids) - LENGTH))
    orig = np.asarray(enc.ids[start : start + LENGTH], dtype="i4")
    if len(orig) != LENGTH:
        raise AssertionError
    spans = {k: [(a - start, b - start) for a, b in v] for k, v in fields.items()}
    supports = [[a, d] for (a, _), (_, d) in zip(spans["subject"], spans["next"], strict=True)]
    docs = {}
    uids = {}
    for j, key in enumerate(VERSIONS):
        changed = orig.copy()
        if j & 1:
            swap(changed, spans["subject"])
        if j & 2:
            swap(changed, spans["adv"])
        body = decoded(tok, changed)
        if "�" in body or not np.array_equal(encode(tok, body), changed):
            return "noncanonical"
        if len(set(body.casefold().split())) < 65:
            return "repetitive"
        for k, m in enumerate(matches):
            slot = k ^ (j >> 1)
            word = matches[slot ^ (j & 1)]["subject"]
            needle = " " + m["aux"] + " " + m["adv"] + " "
            piece = decoded(tok, changed[slice(*spans["subject"][slot])])
            if piece != " " + word:
                raise ValueError("Wrong swapped anchor")
            if body.count(needle) != 1 or body.count(" " + word + needle) != 1:
                return "ambiguous"
        assert np.array_equal(np.sort(orig), np.sort(changed))
        docs[key] = changed
        uids[key] = text_key(body)
    if len(set(uids.values())) != 4:
        raise ValueError("Duplicate intervention")
    a, b = matches
    info = dict(
        start=start,
        spans={k: [list(x) for x in v] for k, v in spans.items()},
        supports=supports,
        uids=uids,
        auxiliary=a["aux"],
        positive=b["adv"],
        size=len(decoded(tok, orig).encode()),
        words=len(decoded(tok, orig).split()),
        edited_signs=len(np.flatnonzero(orig != docs["markers"])),
        edited_anchor=len(np.flatnonzero(orig != docs["anchors"])),
    )
    assert info["edited_signs"] >= 2 and info["edited_anchor"] >= 2
    assert len({len(decoded(tok, r).encode()) for r in docs.values()}) == 1
    return docs, info


def grouped(chosen):
    seen = {}
    parent = list(range(len(chosen)))

    def label(j):
        while parent[j] != j:
            parent[j] = parent[parent[j]]
            j = parent[j]
        return j

    for i, (_, info, runs) in enumerate(chosen):
        for key in runs | {info["source_question"], info["prompt_pair"]}:
            a, b = label(i), label(seen.setdefault(key, i))
            parent[max(a, b)] = min(a, b)
    return [label(i) for i in range(len(chosen))]


def prepare(tok):
    seen = set()
    counts = Counter()
    chosen = []
    for row in records():
        text = row["context"]
        uid = text_key(text)
        if uid in seen:
            continue
        seen.add(uid)
        pairs = [(a, b) for a, b in prospective(text) if a["aux"] == b["aux"]]
        if not pairs:
            continue
        counts["with_pair"] += 1
        enc = tok.encode(text, add_special_tokens=False)
        for a, b in sorted(
            pairs, key=lambda p: (-abs(p[0].start() - p[1].start()), p[0].start(), p[1].start())
        ):
            result = generate(tok, text, enc, (a, b))
            if isinstance(result, str):
                counts["attempt_" + result] += 1
                continue
            docs, info = result
            prompt = [a["aux"], b["adv"], *sorted([a["subject"].lower(), b["subject"].lower()])]
            info.update(
                source=uid,
                source_question=text_key(" ".join(row["qas"][0]["question"].casefold().split())),
                prompt_pair=text_key(" ".join(prompt)),
            )
            runs = set()
            for v in docs.values():
                runs.update(parts(v))
                lexical = decoded(tok, v).casefold().split()
                runs.update(tuple(lexical[j : j + 16]) for j in range(len(lexical) - 15))
            chosen.append((docs, info, runs))
            counts["chosen"] += 1
            break
    chosen.sort(key=lambda t: t[1]["source"])
    group = grouped(chosen)
    dev = set(sorted(set(group))[: max(1, (len(set(group)) + 4) // 5)])
    split = {"dev": [], "held": []}
    info = dict(source=SHA, counts=dict(counts), length=LENGTH, variants=list(VERSIONS))
    for k in split:
        info[k] = []
    for i, (docs, spec, _) in enumerate(chosen):
        k = "dev" if group[i] in dev else "held"
        split[k].append(docs)
        info[k].append(dict(**spec, group=group[i]))
    if SPEC.exists():
        if json.loads(SPEC.read_text()) != info:
            raise ValueError("Polarity sources changed")
    else:
        save_json(SPEC, info)
    return split, info


if __name__ == "__main__":
    tok = checked()
    data, spec = prepare(tok)
    print(spec["counts"], flush=True)
    for k in data:
        print(k, len(data[k]), len(set(s["group"] for s in spec[k])), flush=True)
    for i, entry in enumerate(data["dev"]):
        z = entry["original"]
        print(i, [decoded(tok, z[slice(*span)]) for span in spec["dev"][i]["supports"]], flush=True)
