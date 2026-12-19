"""Write unlabelled MRQA requests together with the original eight candidate IDs."""

import json
import sys

import numpy as np

from src.data import CACHE

from .mrqa import data, read


def export(split):
    d = data(split)
    ids, b, obs = read(d, split)
    assert np.isfinite(b).all()
    assert ids.shape == b.shape == (len(d.qs), 8)
    path = CACHE / "aperture" / f"transfer-{split}.json"
    path.write_text(json.dumps(dict(doc=d.docs, query=d.qs, ids=ids.tolist())))
    print(
        split,
        len(d.docs),
        len(d.qs),
        len(np.unique(ids)),
        min(map(len, d.qs)),
        min(map(len, d.docs)),
        flush=True,
    )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        export(split)
