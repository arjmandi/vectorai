"""Package the small quotation writer for editing ordinary English examples offline."""

import argparse
import base64
import hashlib
import html
import json

from .lab import LAB, OUT, ROOT, table

FILE = OUT / "Vectorai-Quotations.html"
TEMP = ROOT / "tmp" / "quotation-model.json"
PREFIX = '<script id="weights" type="application/json">'
MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def dump(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )


def encode():
    import torch

    from experiments.absence_fit import restore
    from src.absence_archive import ROLES
    from src.data import CACHE
    from src.fact_codec import RELATIONS

    torch.set_num_threads(1)
    model = restore("flow", "many")
    items, binary = [], bytearray()

    def add(name, value):
        a = value.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
        items.append((name, int(a.size)))
        binary.extend(a.tobytes())

    flags = model.flag.weight
    add("emb", model.cache)
    add("flag", flags)
    add("position", model.position.weight)
    for i, block in enumerate(model.sections):
        for name, a in block.state_dict().items():
            add(f"b{i}.{name}", a)
    for name in ("weight", "bias"):
        add("norm." + name, getattr(model.norm, name))
        subset = [2 * RELATIONS.index(k) + j for k in ROLES for j in (0, 1)]
        add("out." + name, getattr(model.out, name)[subset])

    tokenizer = json.loads((CACHE / "msmarco" / "tokenizer.json").read_text())
    vocab = tokenizer["model"]["vocab"]
    words = sorted(vocab, key=vocab.get)
    assert all(vocab[k] == i for i, k in enumerate(words))
    assert len(words) == 30522 and words[100:103] == ["[UNK]", "[CLS]", "[SEP]"]
    cut = next(
        float(r["cut"]) for r in table("absence_closed_decision") if r["method"] == "flow_many"
    )
    state = {
        "model": MODEL,
        "revision": REVISION,
        "cut": cut,
        "roles": ROLES,
        "words": words,
        "parts": items,
        "sha256": hashlib.sha256(binary).hexdigest(),
        "data": base64.b64encode(binary).decode("ascii"),
    }
    TEMP.write_text(dump(state))
    return state


def recover(path=FILE):
    return json.loads(path.read_text().split(PREFIX, 1)[1].split("</script>", 1)[0])


def render(state):
    assert state["sha256"] == hashlib.sha256(base64.b64decode(state["data"])).hexdigest()
    blocks = [
        ("/*STYLE*/", "quotation.css"),
        ("/*CORE*/", "quotation-core.js"),
        ("/*APP*/", "quotation-app.js"),
    ]
    text = (LAB / "quotation.html").read_text()
    for key, file in blocks:
        if text.count(key) != 1:
            raise ValueError(f"{key} slot missing")
        text = text.replace(key, (LAB / file).read_text())
    assert text.count(PREFIX + "%MODEL%") == 1
    text = text.replace("%NOTICE%", html.escape((LAB / "Apache-2.0.txt").read_text().strip()))
    return text.replace("%MODEL%", dump(state))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--export", action="store_true", help="Export fitted weights into tmp.")
    action.add_argument(
        "--rebuild", action="store_true", help="Rebuild using the weights in output."
    )
    action.add_argument("--check", action="store_true", help="Check all content against sources.")
    args = parser.parse_args()
    if args.export:
        state = encode()
        print(TEMP.name, state["sha256"], len(state["data"]))
        return
    state = recover() if args.check or args.rebuild else json.loads(TEMP.read_text())
    text = render(state)
    if args.check:
        if FILE.read_text() != text:
            raise ValueError("Mismatch between source and deliverable")
    else:
        FILE.write_text(text)
    print(FILE.name, FILE.stat().st_size, hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
