import csv
from types import SimpleNamespace

import pytest
from test_velocity_fit import mock

from experiments import velocity_select as train
from src.folio_handles import commit
from src.velocity_fit import DEPTHS, PLANS, RISKS


def test_training_only(tmp_path, monkeypatch):
    docs = [mock(i) for i in range(118)]
    prefix = list(range(106))

    class Item:
        def __init__(self, j):
            self.article = j

        def open(self):
            return SimpleNamespace(prefix=prefix)

        def requests(self):
            return dict(tails=[[3] * int(n) for n in docs[self.article].length])

    refs = [Item(i) for i in range(118)]

    def read(q):
        x = docs[q.article]
        info = dict(
            sha256=str(552 + q.article),
            prefix=len(prefix),
            article=q.article,
            suffix=commit(q.requests()["tails"]),
            document=commit(prefix),
        )
        return info, dict(state=x.state, small=x.small, final=x.final)

    with (tmp_path / "folio_velocity_train.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=read(refs[0])[0].keys())
        writer.writeheader()
        writer.writerows(read(q)[0] for q in refs)
    monkeypatch.setattr(train, "RESULTS", tmp_path)
    monkeypatch.setattr(train, "STORE", tmp_path / "compiled.npz")
    monkeypatch.setattr(train, "check_seals", lambda *a: None)
    monkeypatch.setattr(train, "read", read)
    monkeypatch.setattr(train, "references", lambda k: refs if k == "train" else [])
    train.main()
    g, e = train.load_models()
    assert len(g) == len(e) == len(PLANS)

    def rows(name):
        with (tmp_path / f"velocity_{name}.csv").open() as f:
            return list(csv.DictReader(f))

    assert len(rows("profiles")) == 2 * len(DEPTHS) * len(PLANS)
    assert len(rows("reserve")) == len(RISKS) * 5 * len(PLANS)
    assert len(rows("fit")) == 1
    assert sum(int(x["selected"]) for x in rows("choices")) == len(DEPTHS) * len(PLANS)
    train.STORE.write_bytes(train.STORE.read_bytes()[:-1])
    with pytest.raises(ArithmeticError):
        train.load_models()
