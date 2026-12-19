"""Role reversal. Both sentences have precisely the same words and opposite truth conditions."""

import numpy as np
import torch

from src.encoder import Encoder
from src.field import WEIGHTS, exact_root, load, neural_root
from src.memory import encode_level

from .common import dump, write

NAMES = "Lily Jack Rachel Ben Leo Adam Nora Ruth Owen Daniel Maya Jason Max Sam Maria Lucy Sara Miles Noah Henry Mary James Anna Alex Nina Joe Jake Tom Grace Emma Judy Ryan Eva Alan John Ella Grace Chloe Jane Paul Carl Helen Meg Kevin Omar Sean Rose Eric Alice Jacob Beth David Jill Mark Helen Sally Tony Oliver Laura Oliver Felix Joy Luke Jane Amy Frank".split()
ITEMS = "coin compass feather key pen notebook parcel ring book pearl violin lantern watch ticket envelope cup candle ribbon painting shell card bag bottle scarf orange mirror hat ball letter drum fork clock".split()
VERBS = ["gave", "handed", "passed", "sent"]


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(20261213)
    enc = Encoder()
    model = load()
    pairs = []
    queries = []
    truth = []
    facts = []
    for i in range(128):
        a, b = rng.choice(sorted(set(NAMES)), 2, replace=False)
        item = rng.choice(ITEMS)
        v = rng.choice(VERBS)
        flip = int(rng.integers(2))
        seq = [(a, b), (b, a)][:: 1 - 2 * flip]
        x = [f"{sender} {v} the {item} to {recipient}." for sender, recipient in seq]
        assert sorted(enc.tok.encode(x[0])) == sorted(enc.tok.encode(x[1]))
        pairs += x
        for subject in (a, b):
            queries.append(f"Who received the {item} from {subject}?")
            slot = 0 if seq[0][0] == subject else 1
            truth.append(slot)
            facts.append(
                dict(
                    pair=i + 1,
                    record0=x[0],
                    record1=x[1],
                    question=queries[-1],
                    correct=slot,
                    reference=seq[slot][1],
                )
            )
    p = enc.features(pairs)
    q = enc.features(queries)
    predictions = {
        name: []
        for name in [
            "bag",
            "hidden",
            "projected",
            "weighted",
            "gradient_exact",
            "diffusion",
            "role_field",
            "role_lookup",
        ]
    }
    par = []
    roles = []
    for i in range(0, len(pairs), 2):
        chunk = slice(i, i + 2)
        h = p["hidden"][chunk]
        probe = q["hidden"][chunk]
        m = encode_level(h, np.array([1, 1]), 1)
        s, b = m.params(probe)
        par.append(b)
        predictions["bag"].extend([0, 0])
        predictions["hidden"].extend(np.argmax(probe @ h.T, 1))
        predictions["projected"].extend(np.argmax(s, 1))
        predictions["weighted"].extend(np.argmax(b @ WEIGHTS, 1))
        # The controlled grammar permits *explicit* binding. Query and records have fixed slots.
        senders = [sentence.split()[0] for sentence in pairs[chunk]]
        query_senders = [sentence.split()[-1].strip("?") for sentence in queries[chunk]]
        match = np.equal.outer(query_senders, senders)
        roles.append(np.repeat(np.where(match, 1.0, -1.0)[..., None], 4, axis=2))
        predictions["role_lookup"].extend(np.argmax(match, 1))
    par = np.concatenate(par)
    for k, out in [
        ("diffusion", neural_root(model, par)),
        ("gradient_exact", exact_root(par)),
        ("role_field", neural_root(model, np.concatenate(roles))),
    ]:
        predictions[k] = out.argmax(1).tolist()
    rows = []
    for k, v in predictions.items():
        yes = np.equal(v, truth)
        for r, z in zip(facts, v, strict=True):
            r[k] = int(z)
        rows.append(
            dict(
                method=k,
                n=len(yes),
                correct=int(yes.sum()),
                accuracy=float(yes.mean()),
                pairs_both=int(yes.reshape(-1, 2).all(1).sum()),
            )
        )
        print(rows[-1], flush=True)
    write("swaps", rows)
    dump("swaps", facts)


if __name__ == "__main__":
    main()
