"""Independent, no-alias reproduction of the scoring convention used with edited examples."""

from collections import Counter

from .fact_metrics import answer, grade, harmonic, links, plain, put
from .two_sentences import metric


def result(raw, response, aliases):
    text, spans, selected, labels, op = response
    q = answer(text)
    ref = answer(raw["answer"])
    basic = grade(q, ref)
    all_forms = [basic] + [grade(q, answer(x)) for x in aliases.get(raw["answer_id"], ())]
    sent = metric({tuple(x) for x in selected}, {tuple(x) for x in raw["supporting_facts"]})

    def words(triples):
        return {tuple(plain(x) for x in row) for row in triples}

    said, asked = words(labels), words(raw["evidences"])
    facts = links(len(said & asked), len(said), len(asked))
    p, r = [basic[i] * sent[i] * facts[i] for i in (2, 3)]
    joint = basic[0] * sent[0] * facts[0], harmonic(p, r), p, r
    out = {}
    for prefix, v in zip(("", "sp_", "evi_", "joint_"), (basic, sent, facts, joint), strict=True):
        put(out, prefix, v)
    out.update(
        alias_em=max(v[0] for v in all_forms),
        alias_f1=max(v[1] for v in all_forms),
        unknown=int(op == "unknown"),
        answer=int(bool(q)),
        quotes=len(spans),
        nested=int({(t, j) for t, j, *_ in spans} <= {tuple(v) for v in selected}),
    )
    return out


def text_at_support(raw):
    """Allow duplicates, but flag titles whose locations are ambiguous or absent."""
    documents = {}
    for name, pieces in raw["context"]:
        documents.setdefault(name, []).append(pieces)
    anchors = Counter()
    for title, j in raw["supporting_facts"]:
        phrases = {"".join(d[j].split()) for d in documents.get(title, ()) if 0 <= j < len(d)}
        if len(phrases) != 1:
            return None
        anchors[title, phrases.pop()] += 1
    return anchors


def compare(raw, original, text, earlier):
    prev = answer(earlier)
    old = answer(original["answer"])
    changed = answer(raw["answer"])
    new = answer(text)
    ok, was = new == changed, prev == old
    return dict(
        changed_key=int(old != changed),
        retain=int(new == prev),
        retain_raw=int(text == earlier),
        lost=int(was and not ok),
        won=int(not was and ok),
        both=int(was and ok),
        copy_em=int(prev == changed),
        copy_f1=grade(prev, changed)[1],
        old_answer=int(new == old),
        stale=int((changed != old) and new == old),
    )
