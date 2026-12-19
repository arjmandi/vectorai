import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from src.bluebell import paths
from src.jonquil import Inputs, encode
from src.lilac import Input
from src.myrtle_data import Panel
from src.myrtle_data import encode as first


def data():
    tokenizer = Tokenizer(
        models.WordLevel({"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "?": 3}, unk_token="?")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    q = Input(
        " ".join([("House " * 27) + k + "." for k in ("road", "shop", "store")]), "Is there a shop?"
    )
    plans = np.array([sum(1 << j for j in v.sections) for v in paths(q)])
    assert plans[0] == 0 and plans[-1] == 7
    a = 1 if plans[1] != 1 else 2
    new = np.array([0, a, 7, 7])
    codes = np.stack([plans, new, new, plans])
    earlier = Panel(**first(tokenizer, [q, q]))
    return tokenizer, [q, q], np.stack([codes, codes]), earlier


def test_identical_displays_share_scores_only_within_each_question():
    d = encode(*data())
    earlier = d["lookup"][:, 0]
    n = int(d["base"])
    assert np.array_equal(d["lookup"][:, 1], d["lookup"][:, 2])
    assert len(d["ptr"]) == 3
    assert not set(d["lookup"][0].flat) & set(d["lookup"][1].flat)
    old = np.arange(n * 3, dtype=np.float32).reshape(n, 3)[earlier]
    model = Inputs(Panel(d["ids"], d["ptr"], np.arange(2)), d["lookup"], d["words"], d["used"], n)
    votes = model.attach(old, np.arange(6, dtype=np.float32).reshape(2, 3))
    assert np.array_equal(votes[:, 0], old) and np.array_equal(votes[:, 3], old)
    assert np.array_equal(votes[:, 1, 1], np.arange(6).reshape(2, 3))


def test_reject_removal_of_previous_sentence():
    tokenizer, q, codes, earlier = data()
    codes[0, 1, 1:3] = [1, 2]
    with pytest.raises(ValueError):
        encode(tokenizer, q, codes, earlier)
