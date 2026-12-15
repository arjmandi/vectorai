"""Content pins for MultiSpanQA and the optional external SpanQualifier reader."""

import sys

from src.edge_data import digest
from src.enumeration import DIR

from .fetch import download

DATA = "https://multi-span.github.io/data/"
HUB = "https://huggingface.co/"
BASE = HUB + "microsoft/deberta-v3-base/resolve/8ccc9b6f36199bec6961081d44eb72fb3f7353f3/"
EXTRA = (
    HUB + "ivabojic/deberta-v3-base_MultiSpanQA/resolve/e30b0b5d2dc4b89fb96eb0cd601fe4123ca86f72/"
)
PINS = {
    "MultiSpanQA_data.zip": (
        DATA,
        "f192915e34e4d9b03bd917e9e20ff4dd204da8f1fdbdb175432485c7028905bb",
    ),
    "MultiSpanQA_expand_data.zip": (
        DATA,
        "3d122069b31e0505efe1f42ad3df16ba44c37231ecab055d104f6d5f47554499",
    ),
    "eval_script.py": (DATA, "27d969b53c0111fc908c2b9a5a96fca4773c188fadbd9f549007429691434f0f"),
    "spanqualifier/config.json": (
        BASE,
        "649f6a1ec33c6bdd9a6486d5c66019d461139e54957073eafe9bbc2d34c75b0b",
    ),
    "spanqualifier/spm.model": (
        BASE,
        "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd",
    ),
    "spanqualifier/tokenizer_config.json": (
        BASE,
        "3f3978e0c036f2c2588cac34a6047cbb0af0b0dc1814254e291028529805496d",
    ),
    "spanqualifier/inference_spanqualifier_hf.py": (
        EXTRA,
        "7684b80d00784b3b584671724e173082a481eaa46d63bab93a789bed674cf449",
    ),
    "spanqualifier/pytorch_model.bin": (
        EXTRA,
        "8f1ba2f8500f0591e4364a32eaebb1363064b4aaf9877c2bb51d97e922ff1ce9",
    ),
}


def verify(key, fetch=False):
    base, wanted = PINS[key]
    p = DIR / key
    if fetch:
        download(base + p.name, p)
    if digest(p) != wanted:
        raise OSError("Unrecognized asset " + key)
    return p


if __name__ == "__main__":
    for key in PINS:
        if "/" in key and "--reader" not in sys.argv:
            continue
        path = verify(key, "--check" not in sys.argv)
        print(path.name, path.stat().st_size, PINS[key][1], flush=True)
