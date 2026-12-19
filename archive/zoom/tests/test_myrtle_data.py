import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from src.lilac import Input
from src.myrtle_data import Panel, encode


def test_repeated_displays_share_only_within_the_same_request():
    row = Input("The store did not open. It was raining.", "Did it open?")
    tokenizer = Tokenizer(
        models.WordLevel({"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "?": 3}, unk_token="?")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    p = Panel(**encode(tokenizer, [row, row]))
    np.testing.assert_array_equal(p.lookup, [[0, 1, 1, 1], [2, 3, 3, 3]])
    ids, mask = p.inputs([0, 2, 3, 1])
    assert ids.shape == mask.shape and ids.shape[1] % 8 == 0
    np.testing.assert_array_equal(ids[[0, 2]], ids[[1, 3]])
    assert np.all(ids[~mask] == 0) and mask[0].sum() < mask[-1].sum()
    assert ids[3, mask[3]].tolist() == tokenizer.encode(row.passage, row.question).ids
