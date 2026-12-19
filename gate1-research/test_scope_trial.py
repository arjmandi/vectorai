"""Independent lexical and assignment checks for the four-version protocol."""

from types import SimpleNamespace

import numpy as np
import pytest
import scope_fit
from scope_bind import answers, one, prompt
from scope_grade import trace
from scope_report import ADJUST, PRIMARY, summary
from scope_sources import VERSIONS, text_key


class Letters:
    def encode(self, x, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(a) for a in x])

    def decode(self, y, skip_special_tokens=False):
        return "".join(chr(j) for j in y)


def letters(s):
    return np.array(Letters().encode(s).ids, dtype="i8")


def test_joint_swaps():
    tok = Letters()
    sources = []
    for j, _ in enumerate(VERSIONS):
        left, right = ("alpha", "bravo") if not j & 1 else ("bravo", "alpha")
        a, b = ("not", "yet") if not j & 2 else ("yet", "not")
        z = letters(f"The {left} was {a} blue and the {right} was {b} red.")
        spans = answers(tok, z, [prompt("was", "not"), prompt("was", "yet")])
        sources.append((int(spans[0, 0]), tok.decode(z[slice(*spans[0])])))
        assert bool(spans[0, 0] > spans[1, 0]) == bool(j & 2)
    assert len(set(sources)) == 4
    assert [w for _, w in sources] == [" alpha", " bravo", " bravo", " alpha"]


@pytest.mark.parametrize(
    "s",
    [
        "A book was not was not red.",
        "A car was not fast. A dog was not slow.",
        "A light was nothing.",
        "A book was not.",
        "a 123 was not red.",
    ],
)
def test_query_failure(s):
    assert one(Letters(), letters(s), prompt("was", "not")) == (-1, -1)
    with pytest.raises(ValueError):
        one(Letters(), letters(s), "what?")


def test_require_visible_support():
    tok = Letters()
    s = "A bird was not fast."
    end = s.index(" was")
    q = prompt("was", "not")
    doc = SimpleNamespace(
        text=s,
        ids=letters(s),
        question_rows=[
            dict(
                question=q,
                qid=text_key(q),
                site=0,
                spans=[(1, end)],
                answers=["bird"],
                support=[1, len(s) - 1],
            )
        ],
    )
    for body, correct in ((s, 1), (s.replace("fast", "slow"), 0)):
        ids = letters(body)
        got = trace(tok, doc, ids, answers(tok, ids, [q]))[0]
        assert got["located"] == got["exact"] == 1 and got["verified"] == correct
        assert got["levels"] == [0, 0, 0]
    assert trace(tok, doc, doc.ids, [(-1, -1)])[0]["present"] == 0


def test_pruning_matches_full_menu(monkeypatch):
    f = scope_fit
    labels = np.array([0, 1, 1])
    g = np.zeros(3, dtype="i8")
    p = {"groups": np.array([[0, 1]])}
    bank = np.array([[0, 0], [1, 0]])

    def posterior(k, pkt, p, public):
        choice = np.array([0, 1, 1]) if pkt["n"] in (1, 4) else np.array([1, 1, 0])
        return np.eye(2)[choice], dict(calls=1)

    def initial(g, p, q, x, soft):
        return q.argmax(1).reshape(3, 1) + int(not soft), q.argmax(1)

    monkeypatch.setattr(f, "embeddings", lambda m: None)
    monkeypatch.setattr(f, "initial", initial)
    monkeypatch.setattr(f, "predict", posterior)
    monkeypatch.setattr(f, "context", lambda m, x: x)
    monkeypatch.setattr(f, "tag", lambda buf, opt, soft: (buf, opt, soft))
    choices = [(n, dict(g=g, n=n), 0) for n in f.MENU]
    prep = (labels, 10.0, {}, choices, 0.0)
    h = labels.reshape(3, 1)
    a, old = f.choose(h, None, p, bank, None, prep, "c_field", exhaustive=True)
    b, new = f.choose(h, None, p, bank, None, prep, "c_field")
    assert a == b and a[0] == 1 and a[2] is True and old["index"] == new["index"]
    assert old["lifts"] == 40 and new["skipped"] == 24 and new["lifts"] == 2
    assert new["identical"] == 14
    assert all(r[0] is not None or r[1] > 0 for r in new["trace"])


def test_denominators():
    def item(j):
        a = dict(
            method="demo",
            i=j,
            pieces=1280,
            questions=8,
            records=4,
            correct=1200,
            sse=j * 4.0,
            energy=9.0,
            center=8.0,
        )
        for k in ("support", "subject", "aux", "adv", "next", "relation", "literal"):
            a[k] = 4 - j
        for key in ("neural", "binding"):
            for name in ("verified", "exact", "located", "present", 48, 112, 224):
                a[f"{key}_{name}"] = 8 - j
            for name in ("negative", "positive", "both"):
                a[f"{key}_{name}"] = 4 - j
            a[f"{key}_four"] = 1 - j
        return a

    z, r = summary([item(0), item(1)], np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]]))
    assert set(PRIMARY) <= set(z) and ADJUST == 22
    assert z["binding_four"].tolist() == [50.0, 100.0, 0.0]
    assert z["binding_verified"].tolist() == [93.75, 100.0, 87.5]
    assert r["rrse"] == 50 and r["support"] == 7 and r["questions"] == 16
