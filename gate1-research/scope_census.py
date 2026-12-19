"""What supports a two by two subject and polarity intervention without changing the piece count?"""

import hashlib
import re
from collections import Counter
from functools import lru_cache

from scope_inventory import choices, records, sites
from surface_fit import ROOT, checked

from common import save_json

BAD = set(
    """it he she we they you who which whom there here this these those some that what when someone one no all any none both many most another its and but or how whatever than an the else once part every where each as if much other while anyone himself herself themselves do to on is are was were has have with can would will could may might did be being been at from for by of in then so thus well video transcript content feature page information time rights copyright site player search file account software browser website you nobody english""".split()
)
BAD_RIGHT = set(
    """the a an with for from also still not never no only now already originally in on into then by of available available' found able such likely called said seen at taken there like after known known' be as that subject really all it if his her its their more than alleged permitted common considered""".split()
)
ADVERBS = (
    "also",
    "still",
    "then",
    "later",
    "often",
    "once",
    "always",
    "originally",
    "actually",
    "already",
    "first",
)


def prospective(text):
    for a, b in choices(sites(text)):
        if a["adv"] != "not" or b["adv"] not in ADVERBS:
            continue
        if not 75 <= abs(b.start() - a.start()) <= 1250:
            continue
        if any(x["subject"].lower() in BAD or x["next"].lower() in BAD_RIGHT for x in (a, b)):
            continue
        if not all(re.fullmatch(r"[a-zA-Z]{3,}", x["subject"]) for x in (a, b)):
            continue
        if a["subject"].lower() == b["subject"].lower() or a["next"].lower() == b["next"].lower():
            continue
        if a["subject"].endswith("s") != b["subject"].endswith("s") and a["aux"] != b["aux"]:
            continue
        yield a, b


def unit(tok):
    @lru_cache(maxsize=30000)
    def single(word):
        return len(tok.encode(" " + word, add_special_tokens=False).ids) == 1

    return single


def main():
    tok = checked()
    one = unit(tok)
    seen = set()
    counts = Counter()
    examples = []
    for row in records():
        text = row["context"]
        uid = hashlib.sha256(text.encode()).hexdigest()
        if uid in seen:
            continue
        seen.add(uid)
        possible = set()
        for a, b in prospective(text):
            same = a["aux"] == b["aux"]
            actors = [a["subject"], b["subject"]]
            possible.add("two_nouns")
            if same:
                possible.add("same_aux")
            if not all(one(w) for w in [*actors, b["adv"], "not"]):
                continue
            possible.add("four_single")
            if same:
                possible.add("single_same_aux")
            if not same and not (a["aux"] in ("was", "is") and b["aux"] in ("was", "is")):
                continue
            possible.add("compatible")
            if len(examples) < 18:
                examples.append([a[0], b[0]])
        counts.update(possible)
    save_json(ROOT / "scope-census.json", dict(excerpts=dict(counts), unique=len(seen)))
    print(dict(counts), examples, flush=True)


if __name__ == "__main__":
    main()
