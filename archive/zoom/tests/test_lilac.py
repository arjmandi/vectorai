import pytest

from src.lilac import inspect_rows, signature, structure, visible


def item(pid=1, q="a", edit=0):
    return dict(
        PassageID=pid,
        QuestionID=q,
        PassageEditID=edit,
        sentence1="Al did visit. Kim did not visit.",
        sentence2="Did Al visit York?",
    )


def test_interface_does_not_depend_on_hidden_info():
    r = item()
    v = visible(r)
    assert v.eligible()
    assert v == visible(dict(r, label="wrong", PassageID=777, PassageEditID=2, question_number=19))
    assert set(vars(v)) == {"passage", "question"}
    assert signature([v]) != signature([v, v])


def test_ids_can_repeat_across_groups_and_missing_pairs_are_counted():
    r = [item(edit=k) for k in range(4)] + [item(2), item(1, "b", 2)]
    n = inspect_rows(r)
    assert (n["n"], n["groups"], n["size4"], n["size1"], n["pair2"]) == (6, 3, 1, 2, 1)
    assert n["unique"] == 1 and n["eligible"] == 6


def test_reject_repeated_edit_or_question_change():
    with pytest.raises(ValueError):
        structure([item(), item()])
    with pytest.raises(ValueError):
        structure([item(), dict(item(edit=2), sentence2="Different?")])
