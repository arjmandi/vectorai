"""Causal acquisition of the changes in relevance as a literal passage grows."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from .petal import check

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "tmp" / "tulip"
MODEL = HOME / "model"
PIN = "5f324548f1d20c2b5a450f126fc6ef2fb1126524"
URL = f"https://huggingface.co/mlx-community/Qwen3-Reranker-0.6B-4bit/resolve/{PIN}/"
FILES = {
    "chat_template.jinja": "6f682162495ec5b39fd9005c01b6aa2a74669379fe967039f1e2cbbe8752369d",
    "config.json": "09adff58b65e9305009c9caa4923b3365b18dd2f84135b44168aaf869278bea4",
    "generation_config.json": "81051cd3f6e77013827148d0b8a6ead93f8ac390d5ab805f849199f0af6a08db",
    "model.safetensors": "1d212560a5b1c36186787fdae19f11f20fecfc29bef91522e12a8e0d118f4545",
    "model.safetensors.index.json": "90d82744cdb6b7d093f0b812fc21a49b6ffa9d0084a45428f0cfd01eb4adbe12",
    "tokenizer.json": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    "tokenizer_config.json": "1689852cc9c45010de040c8302a8acdc0d2c4c6c740dd7e9dd0a8c704e16eada",
}
LABELS = (9693, 2152)
SUFFIX = (151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271)
COUNTS = dict(train=24, val=16, test=60)
INSTRUCTION = "Given a question about a book, retrieve a passage that provides the evidence needed to answer the question."


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weights(fetch=False):
    MODEL.mkdir(parents=True, exist_ok=True)
    for name, key in FILES.items():
        dest = MODEL / name
        if not dest.exists() and fetch:
            temp = dest.with_suffix(".pending")
            subprocess.run(
                ["curl", "-LfsS", "--retry", "3", "--max-time", "300", URL + name, "-o", str(temp)],
                check=True,
            )
            check(digest(temp) == key)
            temp.replace(dest)
        check(digest(dest) == key, "Unexpected model file " + name)
    check(list(MODEL.glob("model*.safetensors")) == [MODEL / "model.safetensors"])


def literal_tokenizer(file):
    from tokenizers import Tokenizer

    spec = json.loads(file.read_bytes())
    spec["added_tokens"] = []
    t = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
    t.no_padding()
    t.no_truncation()
    return t


class Prompt:
    def __init__(self):
        from tokenizers import Tokenizer

        spec = (MODEL / "chat_template.jinja").read_text()
        # Read the released template as plain literal text. Never execute a template.
        fixed = "<|im_start|>system" + spec.split("<|im_start|>system")[1].split("<Instruct>")[0]
        suffix = spec.split("{{ document_text }}")[1].rstrip("\n") + "\n\n"
        t = Tokenizer.from_file(str(MODEL / "tokenizer.json"))

        def part(v):
            return tuple(t.encode(v, add_special_tokens=False).ids)

        self.front = part(fixed)
        check(part(suffix) == SUFFIX and part("yes") == LABELS[:1] and part("no") == LABELS[1:])
        self.t = literal_tokenizer(MODEL / "tokenizer.json")
        check(self.front[:3] == (151644, 8948, 198) and self.front[-3:] == (151644, 872, 198))

    def __call__(self, q, excerpt):
        check(q.strip())
        raw = f"<Instruct>: {INSTRUCTION}\n<Query>: {q}\n<Document>: {excerpt}"
        content = self.t.encode(raw, add_special_tokens=False).ids
        check(max(content) < 151643)
        query = (*self.front, *content, *SUFFIX)
        check(len(query) < 32768)
        return query


def grid(a, b, bounds, step=8):
    check(0 <= a < b and step >= 1)
    cuts = set(range(a, b, step)) | {b}
    low = int(np.searchsorted(bounds, a, "right"))
    high = int(np.searchsorted(bounds, b, "left"))
    cuts.update(map(int, bounds[low:high]))
    out = sorted(cuts)
    check(out[0] == a and out[-1] == b and max(np.diff(out)) <= step)
    return out


def path(book, kind):
    return HOME / (str(book) + "-" + kind + ".npz")


def package(rows, **values):
    check(rows and all(len(r) for r in rows))
    lengths = np.array(list(map(len, rows)), dtype="i")
    seq = np.concatenate([np.asarray(x, dtype="i") for x in rows])
    return dict(ids=seq, ptr=np.r_[0, np.cumsum(lengths, dtype="i")], **values)


def unpack(d):
    ptr = d["ptr"]
    check(ptr[0] == 0 and ptr[-1] == len(d["ids"]) and np.all(np.diff(ptr) > 0))
    return [d["ids"][i:j].tolist() for i, j in zip(ptr, ptr[1:], strict=False)]


def save(f, data):
    if not f.exists():
        pending = f.with_suffix(".part.npz")
        np.savez_compressed(pending, **data)
        pending.replace(f)
    with np.load(f) as z:
        check(set(z) == set(data) and all(np.array_equal(z[k], v) for k, v in data.items()))
    return digest(f)


def source(book, sha, kind="raw"):
    f = path(book, kind)
    check(digest(f) == sha)
    with np.load(f) as z:
        d = dict(z)
    rows = unpack(d)
    m = d["items"]
    edges = d["edges"]
    check(m.shape == (len(rows), 7) and len(rows) == int(edges[-1]) and edges[0] == 0)
    check(np.all(np.diff(edges) >= 2) and all(tuple(r[-len(SUFFIX) :]) == SUFFIX for r in rows))
    for k, (a, b) in enumerate(zip(edges, edges[1:], strict=False)):
        q = m[a:b]
        check(np.all(q[:, :5] == q[0, :5]) and q[0, 0] == k // 8 and q[0, 1] == k % 8)
        check(q[0, 5] == q[0, 3] < q[-1, 5] == q[0, 4])
        check((np.diff(q[:, 5]) > 0).all() and (np.diff(q[:, 5]) <= 8).all())
    return d, rows
