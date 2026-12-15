"""Learn entity spelling from training triples. Do not load the evaluator's alias file."""

from collections import Counter, defaultdict
from time import perf_counter

from src.fact_labels import match_triples, title_score
from src.two_scoring import surface
from src.two_titles import PARENS, normalized
from src.twowiki import separated

from .common import write
from .fact_data import WORK
from .fact_history import save
from .fact_invariants import eligible_ids
from .two_titles import december, selected

TRAIN_NAMES = WORK / "names.zst"


def strongest(counter):
    return min(counter, key=lambda x: (-counter[x], x))


def build():
    time = perf_counter()
    subjects = defaultdict(Counter)
    pairs = defaultdict(Counter)
    forms = defaultdict(Counter)
    names = defaultdict(Counter)
    stats = Counter()
    for raw in december("train"):
        q, key = separated(raw)
        if not selected(q, "fit"):
            continue
        table = surface(q)
        known = {t for t, j in key}
        triples = raw["evidences"]
        ids = eligible_ids(raw, "fit")["evidences_id"] or [(None, None, None)] * len(triples)
        tags = match_triples(table, key, triples)[0]
        for (u, r, v), (src, _label, dst) in zip(triples, ids, strict=True):
            for token, num in ((u, src), (v, dst)):
                if num and num.startswith("Q"):
                    names[normalized(token).strip()][num] += 1
            if dst and dst.startswith("Q"):
                pairs[r, normalized(v).strip()][dst] += 1
            candidates = sorted(
                [(title_score(t, u), t) for t in known if (t, r) in tags], reverse=True
            )
            if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
                continue
            t = candidates[0][1]
            subjects[t][u] += 1
            score = "raw" if t == u else "short" if PARENS.sub("", t).strip() == u else "other"
            forms[r][score] += 1
            stats[score] += 1
    simple = {t: strongest(c) for t, c in subjects.items()}
    codes = defaultdict(dict)
    for (r, phrase), ctr in pairs.items():
        codes[r][phrase] = strongest(ctr)
    word = {t: strongest(c) for t, c in names.items()}
    save(TRAIN_NAMES, dict(subjects=simple, entities=codes, terms=word))
    row = dict(
        entities=len(word),
        subjects=len(simple),
        conflicts=sum(len(c) > 1 for c in subjects.values()),
        values=len(pairs),
        ambiguous=sum(len(c) > 1 for c in pairs.values()),
        **stats,
        bytes=TRAIN_NAMES.stat().st_size,
        seconds=perf_counter() - time,
    )
    print(row, flush=True)
    write("fact_names_fit", [row])
    write(
        "fact_names_relations",
        [
            dict(role=r, n=c.total(), raw=c["raw"], short=c["short"], other=c["other"])
            for r, c in sorted(forms.items())
        ],
    )


if __name__ == "__main__":
    build()
