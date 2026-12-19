import numpy as np
import pytest

from src.freesia_pairs import cases
from src.hyacinth import PROBES, decisions, past, probes, roles, swap


def test_removing_scope_cues_cannot_change_actor_candidates():
    q = "Did Anna open the gate?"
    text = "Louis did not open the gate. Anna did open the gate."
    assert (
        roles(q, text)
        == roles(q, text.replace(" not", ""))
        == ("Anna", "Louis", "open", "the gate")
    )
    assert roles(q, text + " George did.") is None
    assert roles(q, "Anna jumped.") is None
    assert roles("Who opened the gate?", text) is None
    assert past("copy") == "copied" and past("play") == "played" and past("share") == "shared"


def test_whole_names_and_label_order():
    p = "Annie did go. Ann did not go."
    assert swap(p, "Ann", "Annie") == "Ann did go. Annie did not go."
    work = probes("Did Ann go there?", p)
    assert work["positive"].options == ("Ann", "Annie") and work["swap_negative"].options == (
        "Annie",
        "Ann",
    )
    assert len(probes("Did Ann go there?", "No clue.")) == 3


def test_joint_offset_invariance_and_orientation():
    rng = np.random.default_rng(116)
    a = -rng.random((len(PROBES), 2, 2))
    margin = decisions(a)["joint"]
    p = PROBES.index("positive")
    q = PROBES.index("negative")
    assert np.isclose(margin, a[p, 0, 0] + a[q, 1, 0] - a[p, 1, 0] - a[q, 0, 0])
    a[p : q + 1, :, 0] -= np.array([41, 2])
    a[p] -= 572.3
    assert np.isclose(decisions(a)["joint"], margin)
    assert np.isclose(decisions(a[:, ::-1])["joint"], -margin)


def test_fallback_is_the_direct_ordinary_choice():
    a = -np.random.default_rng(117).random((len(PROBES), 2, 2))
    a[3:] = np.nan
    r = decisions(a)
    for k in ["joint", "symmetric", "other", "positive", "negative", "polar_difference"]:
        assert r[k] == r["forced"]
    a[3] = 0
    with pytest.raises(ValueError):
        decisions(a)


def test_scorer_uses_only_current_text_and_question():
    from src.freesia import message

    count = 0
    for group in cases():
        for v in group:
            if v.kind != "binary":
                continue
            work = probes(v.question, v.passage)
            count += 1
            assert work["polar"].prompt == message(v.question, (v.passage,))
            assert work["positive"].options == work["negative"].options
            assert work["negative"].options[0] == v.question.split()[1]
    assert count == 432
