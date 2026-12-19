from types import SimpleNamespace

import numpy as np
import pytest

from src.xp_data import Request
from src.xp_eval import BOOK, LEXICAL, RAW, grade_book, methods, native_views, outcomes, scope_input
from src.xp_place import Measurements, Page, place


def test_unavailable_words_and_cross_boundary_credit():
    texts = ["We did not", "go home.", "Okay.", "Hello.", "Word.", "Away."]
    p = Page.from_text(texts)
    docs = (4, 0, 3, 2, 5)
    item = Request("What?", tuple(texts[i] for i in docs), docs, 0)
    v = Measurements(
        np.zeros(5), np.array([[0, len(s)] for s in item.texts]), np.ones((5, 5)), np.arange(6)
    )
    entry = place(p, item, v, 0)
    mark = SimpleNamespace(target="home", original=1)
    panel, raw, reach, n = grade_book(p.text, p.guard, mark, [(4, 5, 1)], item, entry)
    assert n == 1 and panel[:, :, 0].all() and (panel[:, :, BOOK.index("outside")] == 2).all()
    assert panel[:, :, BOOK.index("needs_outside")].all()
    assert reach.tolist() == [1, 0, 1, 1, 1] and not raw[:, RAW.index("hit")].any()
    mark = SimpleNamespace(target="not go", original=0)
    panel, _, reach, _ = grade_book(p.text, p.guard, mark, [], item, entry)
    assert not panel[:, :, 0].any() and not reach.any()


def test_never_join_raw_character_spans_and_no_spurious_hit():
    text = "Left one then right."
    item = Request("Where?", (text,), (0,), -1)
    visible = np.array([[0, 0, 0, 4], [0, 0, 14, len(text)]])
    audit = np.array([[2, 0, 1, 1, 0, 4, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1]])
    assert native_views(audit, visible, item, "left right")[:, RAW.index("hit")].tolist() == [0, 0]
    assert native_views(audit, visible, item, "right")[:, RAW.index("hit")].tolist() == [1, 0]
    with pytest.raises(ValueError):
        native_views(audit, visible[1:], item)


def test_scoped_rebuild_matches_original_masks_and_spacing():
    from src.lantana import catalogue
    from src.lilac import Input

    s = " It was sunny.  They left here. She did not come.  "
    item = Request("Did she come?", (s,), (0,), -1)
    (line,), codes, _ = catalogue([Input(s, item.question)])
    page = Page.from_text([s])
    x = Measurements(
        np.zeros(1),
        np.array([[1, 14], [16, 31], [32, 49]]),
        np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]]),
        np.array([0, 3]),
    )
    entry = place(page, item, x, 0)
    ids, work, _, frames = scope_input(item, entry, line, codes[0])
    assert ids[0].tolist() == [5] * 3 and ids[-1].tolist() == [5] * 3
    assert frames[5] == " It was sunny.\n[...]\nShe did not come.  "
    assert frames[0] == "" and frames[7] == s
    j = methods(False).index(LEXICAL)
    assert np.array_equal(ids[j], codes[0, 1:]) and work[j, :, 3].all()


def test_reversal_and_stable_pairs_are_different_populations():
    raw = []
    for j in range(3):
        for edit in range(4):
            answer = "yes" if edit != 2 or j == 1 else ("no" if j == 0 else "missing")
            raw.append(
                dict(PassageID=j, QuestionID=j, PassageEditID=edit, label=answer, sentence2="Q")
            )
    shape = (len(raw), 4, len(methods(False)))
    z = np.zeros((*shape, 3), "f")
    z[..., 0] = 1
    z[2, 1:, 0, 1] = 3
    token = np.zeros(shape, int)
    token[2, 1:, 0] = 2
    result = outcomes(raw, z, token)
    count = result["denom"].sum(0)
    got = result["metrics"].sum(0)
    assert count.tolist() == [3, 3, 12, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1]
    assert got[0, 0].tolist() == [2, 2, 11, 3, 2, 3, 1, 1, 1, 1, 0, 0, 1, 0]
    assert got[1, 0].tolist() == [1, 1, 10, 3, 1, 3, 0, 0, 0, 2, 0, 0, 1, 0]
    assert result["open"] == 1
    # Deliberately mismatch scores on identical input to test the numerical alarm.
    token[2] = 0
    event = outcomes(raw, z, token)
    assert event["metrics"].sum(0)[0, 0, 9:12].tolist() == [2, 1, 1]
    assert float(event["max_drift"]) == 3


def test_public_panel_against_a_tiny_frozen_ledger(monkeypatch):
    pytest.importorskip("tokenizers")
    from experiments import lantana_inputs, lantana_read, lilac_inputs, lobelia_read, xp_grade
    from experiments.xp_place import pack, unpack
    from experiments.xp_report import prices
    from src import sumac_data
    from src.lantana import catalogue, receipt, samples
    from src.lilac import visible
    from src.myrtle_data import Panel

    class Tiny:
        @staticmethod
        def encode_batch(items):
            return [
                SimpleNamespace(ids=[1, *[ord(c) for c in s], 2, *[ord(c) for c in q], 2])
                for s, q in items
            ]

    raw = []
    for i in range(3):
        for j in range(4):
            answer = "yes" if j != 2 or i == 1 else ("no" if i == 0 else "missing")
            s = "Light fell. They left. " + ("Nobody came." if j == 2 else "Everyone came.")
            raw.append(
                dict(
                    PassageID=i,
                    QuestionID=i,
                    PassageEditID=j,
                    label=answer,
                    sentence2="Did someone come?",
                    sentence1=s,
                )
            )
    rows = [visible(r) for r in raw]
    ledger = catalogue(rows)
    displays, masks, ptr = ledger
    items = [Request(p.question, (p.passage,), (0,), -1) for p in rows]
    texts = [
        (d.render(u), p.question)
        for p, d in zip(rows, displays, strict=True)
        for u in range(d.size)
    ]
    codes = [x.ids for x in Tiny.encode_batch(texts)]
    addr = ptr[:-1, None] + masks
    base = Panel(np.concatenate(codes), np.r_[0, np.cumsum(list(map(len, codes)))], addr)
    p, ix = samples(Tiny, rows, ledger, base, 0, len(rows))
    book = [dict(part="dev", **{k: str(v) for k, v in receipt(p, ix, 0, len(rows)).items()})]
    score = np.array([[1.0, float("Nobody" in s) * 2, 0.0] for s, _ in texts], "f")
    parts = []
    for item in items:
        t = item.texts[0]
        measurements = Measurements(
            np.zeros(1),
            np.array([[0, 11], [12, len(t)]]),
            np.array([[1, 1, 1, 1, 1], [0.2, 0, 0, 0, 0]]),
            np.array([0, 2]),
        )
        parts.append(place(Page.from_text(item.texts), item, measurements, 0))
    sealed = unpack(pack(parts, False), False, len(rows))
    monkeypatch.setattr(lantana_inputs, "started", lambda s: (Tiny, rows, ledger, base))
    monkeypatch.setattr(lantana_read, "observed", lambda s: (masks, ptr, p.length, score))
    monkeypatch.setattr(lobelia_read, "read", lambda a, s: score[addr])
    monkeypatch.setattr(sumac_data, "table", lambda t: book)
    monkeypatch.setattr(lilac_inputs, "dataset", lambda s: raw)
    monkeypatch.setitem(xp_grade.SIZES, "scope_dev", len(rows))
    x, meta = xp_grade.grade_scope("scope_dev", sealed, items)
    xp_grade.audit(x, "scope_dev")
    assert meta["ledger"] == 96 and x["denom"].sum(0)[0] == 3
    assert x["metrics"].sum(0)[0, 0, 6] == 1 and x["metrics"].sum(0)[-1, 0, 6] == 0
    assert x["metrics"].sum(0)[-1, 0, 9] == 2
    assert len(prices(x, [0, 12], False)) == 77
    book[0]["ordered"] = "invalid"
    with pytest.raises(ValueError):
        xp_grade.grade_scope("scope_dev", sealed, items)
