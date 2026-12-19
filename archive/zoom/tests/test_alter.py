import io
import zipfile

import numpy as np
import pytest

from experiments.alter_stats import intervals
from src.alter import FAMILIES, content, family, keys, source
from src.alter_grade import compare, result, text_at_support


def example():
    return dict(
        answer="Meg",
        answer_id="old",
        question="Who?",
        context=[["Alice", ["Meg visits Kit."]]],
        supporting_facts=[["Alice", 0]],
        evidences=[["Meg", "visits", "Kit"]],
    )


def test_no_hidden_keys():
    row = example() | {"_id": "234", "type": "bridge_comparison"}
    q = source(row)
    assert set(q) == {"question", "context", "supporting_facts"}
    assert q["supporting_facts"] == []


def test_stale_id():
    b = example()
    a = b | {"answer": "Kit"}
    old = ["Kit", [["Alice", 0, 0, 3, "Meg"]], [["Alice", 0]], [["Meg", "visits", "Kit"]], "word"]
    r = result(b, old, {"old": ["Kit"]})
    assert r["em"] == 0 and r["alias_em"] == 1 and r["evi_em"] == 1 and r["nested"] == 1
    assert r["joint_em"] == 0
    pair = compare(b, a, "Kit", "Kit")
    assert pair["stale"] == pair["lost"] == 1 and pair["copy_em"] == 0


def test_support_shift():
    a = example()
    b = a | {"context": [["Alice", ["Context.", "  Meg visits Kit."]]]}
    c = b | {"supporting_facts": [["Alice", 1]]}
    assert text_at_support(b) != text_at_support(c) == text_at_support(a)
    for v in (
        a | {"supporting_facts": [["Empty", 0]]},
        a | {"context": [*a["context"], ["Alice", ["extra"]]]},
    ):
        assert text_at_support(v) is None


def test_no_alias_triples():
    a = example()
    values = (
        "Meg.",
        [],
        [["alice", 0]],
        [["Meg!", "visits", "Kit"], ["Meg", "visits", "Kit"]],
        "word",
    )
    r = result(a, values, {})
    assert r["em"] == r["evi_em"] == r["sp_em"] == r["joint_em"] == 1
    for v in ("joint_f1", "joint_prec", "joint_recall"):
        assert r[v] == 1


def test_reader_only_inflates_correct_range():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("safe.json", b'[{"a":3}]')
    with zipfile.ZipFile(buffer) as z:
        info = z.infolist()[0]
        assert content(info, buffer.getvalue()) == b'[{"a":3}]'
        with pytest.raises(ValueError):
            content(info, buffer.getvalue()[:36])
        with pytest.raises(ValueError):
            content(info, b"BAD!" + buffer.getvalue()[4:])
        info.CRC += 1
        with pytest.raises(ValueError):
            content(info, buffer.getvalue())


def test_clusters_and_versions():
    assert len(keys("all")) == 22
    for name in FAMILIES:
        assert len(keys(name)) == 5 and {family(x) for x in keys(name)} == {name}
    with pytest.raises(ValueError):
        keys("x")
    from experiments.alter_stats import MEASURES

    groups = np.array([0, 0, 1, 1, 1])
    table = {}
    for code in ("clean", "adver", *FAMILIES):
        table[code] = {
            m + "_" + k: np.full(5, float(code == "clean"))
            for m in ("flow", "local")
            for k in MEASURES
        }
    primary = [r for r in intervals(table, groups, 50) if r["primary"]]
    assert len(primary) == 5
    for row in primary:
        assert row["delta"] == row["adjusted_low"] == row["adjusted_high"] == -1
