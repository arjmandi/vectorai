from copy import deepcopy

import pytest

from src import folio_data as f


def record(i, j):
    return dict(
        article_id=i,
        source="Gutenberg",
        article=f"A {i} tale",
        set_unique_id=f"{i}.{j}",
        questions=[
            dict(
                options=["left", "right", "up", "down"],
                question=f"{i} goes {j}?",
                question_unique_id=f"k{i}{j}",
                gold_label=3,
            )
        ],
    )


def test_separate_material_deterministic_order():
    records = [record(i, j) for i in [51, 73, 4, 0] for j in (1, 0)]
    source = f.collect(records)
    changed = deepcopy(records)
    for r in changed:
        q = r["questions"][0]
        q["gold_label"] = 0
        q["difficult"] = True
        q["validation"] = ["unexpected"]
    changed.append(dict(source="different"))
    assert source == f.collect(changed[::-1])
    assert len(source) == 4
    for article, requests in source:
        doc = f.document(article, list)
        assert set(doc) == {"prefix", "repeat"}
        assert "".join(doc["prefix"]) == f.OPEN + f.HEAD + article + f.DIVIDER
        assert "".join(doc["repeat"]) == f.REMINDER + f.CLOSE + article
        tails = f.suffixes(article, requests, list, doc["prefix"])
        assert len(tails) == 2
        assert all("A. left\nB. right" in "".join(t) for t in tails)
        assert not any("left" in "".join(t) for t in doc.values())
        with pytest.raises(ValueError):
            f.suffixes(article, requests, list, doc["prefix"][:-1])


@pytest.mark.parametrize(
    "kind", ["document", "key", "author", "question", "options", "empty", "set"]
)
def test_conflicts(kind):
    r = [record(i, j) for i in [5, 8] for j in (1, 0)]
    if kind == "document":
        r[0]["article"] = "another"
    elif kind == "key":
        r[3]["article"] = r[2]["article"] = r[0]["article"]
    elif kind == "author":
        r.pop()
    elif kind == "question":
        r[0]["questions"] = r[2]["questions"]
    elif kind == "options":
        r[1]["questions"][0]["options"].pop()
    elif kind == "empty":
        r[3]["questions"][0]["options"][0] = " "
    else:
        r[1]["set_unique_id"] = r[0]["set_unique_id"]
    with pytest.raises(ValueError):
        f.collect(r)


def test_files_are_separate_and_locked(monkeypatch, tmp_path):
    monkeypatch.setattr(f, "BASE", tmp_path)
    x = f.store("train", "000.doc", dict(prefix=[1, 2]))
    y = f.store("train", "000.queries", dict(tails=[[3], [4]]))
    assert f.store("train", "000.doc", dict(prefix=[1, 2])) == x
    assert f.fetch("train", "000.doc", x) == dict(prefix=[1, 2])
    with pytest.raises(ValueError):
        f.store("train", "000.doc", dict(prefix=[2]))
    with pytest.raises(ValueError):
        f.fetch("train", "000.doc", y)
    with pytest.raises(ValueError):
        f.data("test")
