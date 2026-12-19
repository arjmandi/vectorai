"""Independent browser arithmetic checks on invented English examples, no user text."""

import json
import subprocess
from collections import Counter
from itertools import product

import numpy as np
import torch

from experiments.absence_fit import restore
from src.absence_archive import ROLES
from src.absence_decision import propose
from src.fact_codec import RELATIONS, encode
from src.rates import compile_field

from .quotation import LAB, OUT, TEMP, recover

EXAMPLES = (
    ("The Amber Gate", "The Amber Gate is a 1986 film directed by Mara Wells and Peter Green."),
    ("The Amber Gate", "The Amber Gate was directed by Peter Green."),
    ("The Amber Gate", "The Amber Gate was not directed by Peter Green."),
    ("The Amber Gate", "The Amber Gate was directed by Mara Wells, not Peter Green."),
    ("Briar Station", "Briar Station is a railway station near a disused canal."),
    ("Dana Carter", "Dana Carter (born 12 June 1973 in London) is a British author and editor."),
    ("Dana Carter", "Dana Carter married journalist Tom Lee in 2002."),
    ("Dana Carter", "Dana Carter, a teacher from Paris, died at the age of 78 in Toronto."),
    ("North Harbour", "North Harbour was published in 2007 by Clover Books in Dublin."),
    ("Willow Street", "The film was produced in France and released in March 2007."),
    ("Rene Vale", "Rene Vale was born in 1911 but did not grow up in Paris."),
    ("Martin Lake", "Martin Lake had three children, Frank, Jane and Rose."),
    ("Shore Light", "Shore Light is a 2011 British drama film directed by Daniel Parker."),
    ("Mira Stone", "Mira Stone was born on 12 May 1978 in Paris and married Sam Rowe in 2005."),
    ("Mira Stone", "Mira Stone was born in Paris on 12 May 1978 and died in Rome in 2016."),
)

BOUNDARY = (
    ("O'Neil", "O'Neil & Jones (1998–2001)… €5.50."),
    ("Vera", "Vera visited Zürich, Reykjavík, and São Paulo."),
    ("李", "李 went from 北京 to Osaka at 6:00."),
    ("Photo", "She shared a 📷 and a sketch of the bridge."),
    ("Entry", "<b>Text</b> & <script>test()</script>"),
    ("x", "x " * 508),
    ("x", "x" * 101),
    ("Note", "unheard-of ideas; detailed. On July 4, 2019?"),
    ("Example", "Copy words:\tA\nB C and A.B.C."),
)


def cases():
    for k, (title, source) in enumerate(EXAMPLES):
        for steps in (0, 1, 4, 64, 4096):
            yield title, source, steps, k < 4 and steps in (0, 1)
    for title, source in BOUNDARY:
        yield title, source, 0, False
    rng = np.random.default_rng(97031)
    names = ("Ada", "Tim", "Alexandra", "Lee", "Peter", "Smith", "Robin", "John", "Xu")
    words = sorted(set(" ".join(t for _, t in EXAMPLES).split()))
    for _ in range(160):
        title = str(rng.choice(names))
        yield (
            title,
            " ".join(rng.choice(words, rng.integers(2, 45))),
            int(rng.integers(0, 8)),
            False,
        )


def synthetic():
    for n in range(1, 5):
        yield from product([-1, 0, 1], repeat=2 * n)
    large = float(np.finfo("f").max)
    small = float(np.finfo("f").smallest_subnormal)
    for a in (large, -large, 0, 1, -1):
        for b in (small, -small, large, -large):
            yield (a, b, -a, -b)


def utf16(s, index):
    return len(s[:index].encode("utf-16le")) // 2


def engine(state, trials):
    raw = subprocess.run(
        ["node", str(LAB / "quotation-check.cjs")],
        input=json.dumps(
            {"cases": trials, "extra": list(synthetic()), "model": state}, allow_nan=False
        ).encode(),
        capture_output=True,
    )
    if raw.returncode:
        raise ValueError(raw.stderr.decode()[-1500:])
    return json.loads(raw.stdout)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    trials = list(cases())
    state = json.loads(TEMP.read_text()) if TEMP.exists() else recover()
    assert list(ROLES) == state["roles"]
    report = engine(state, trials)
    model = restore("flow", "many")
    roles = [RELATIONS.index(k) for k in ROLES]
    counts = Counter()
    largest = raw_changed = graded_changed = 0
    for (title, source, steps, _), obj in zip(trials, report.pop("output"), strict=True):
        c = encode(title, (source,))
        idx = np.nonzero(c.shape >= 3)[0]
        np.testing.assert_array_equal(c.ids, obj["ids"])
        np.testing.assert_array_equal(c.shape, obj["flags"])
        np.testing.assert_array_equal(
            [[utf16(source, c.left[j]), utf16(source, c.right[j])] for j in idx], obj["offsets"]
        )
        y = model(torch.tensor(c.ids[None]).long(), torch.tensor(c.shape[None]).long(), steps)[0]
        y = y[:, roles].transpose(0, 1)
        w = (y[:, idx] - y[:, :1]).numpy().reshape(len(roles), -1)
        error = abs(np.array(obj["weights"]) - w)
        largest = max(largest, float(error.max()))
        counts["endpoint_scores"] += error.size
        raw = y.contiguous().numpy()
        inputs = [np.tile(v, (len(roles), 1)) for v in (c.shape >= 3, c.left, c.right)]
        offers = propose(raw, *inputs)
        for k, (v, offer) in enumerate(zip(w, offers, strict=True)):
            actual = tuple(map(tuple, obj["raw"][k]))
            expected = compile_field(v).choose(0)
            raw_changed += int(actual != expected)
            response = tuple(
                (int(c.left[idx[a]]), int(c.right[idx[b - 1]])) for a, b in obj["quotes"][k]
            )
            qualified = offer.spans() if offer.score() > state["cut"] else ()
            graded_changed += int(response != qualified)
            counts["numerical" if steps else "analytic"] += 1
        counts["source_inputs"] += 1
        counts["text_tokens"] += int(len(idx))
    summary = dict(
        **counts,
        max_logit_error=largest,
        price_zero_changes=raw_changed,
        calibrated_changes=graded_changed,
        model=state["sha256"],
        **report,
    )
    print(summary, flush=True)
    if largest > 0.0003 or raw_changed or graded_changed:
        raise AssertionError("Review numerical disagreement")
    (OUT / "quotation_checks.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    run()
