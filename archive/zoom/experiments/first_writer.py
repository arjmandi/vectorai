"""Fresh CPU measurements. No precomputed source states or generated tokens enter a method."""

import argparse
import copy
import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import AutoModelForSeq2SeqLM, GenerationConfig

from src.accounts import Account
from src.data import OUT
from src.excerpts import Aim
from src.headline import clip
from src.removal import quantize
from src.scope import Scope, cues
from src.title_choice import Predictor, describe

from .accounts_data import CAPS, inputs
from .first_learn import ARMS, Model, checkpoint
from .first_pass import BASE, BOOK, NHEAD, D, Start
from .first_select import CONFIG, extract
from .phrase_data import features
from .phrase_inputs import expose

CHOICE = OUT / "first-title.json"
FAMILIES = {"short": "first_bart", "tiny": "first_pegasus"}
TRIAL = BASE / "live"


def cohort(part, per_group):
    rows = inputs()[0][part]
    selected = []
    for group in (False, True):
        idx = [i for i, (_, ref) in enumerate(rows) if ref[1] and bool(ref[0]) == group]
        selected += sorted(
            idx, key=lambda j: hashlib.sha256(f"timing-first:{j}".encode()).hexdigest()
        )[:per_group]
    assert len(set(selected)) == 2 * per_group
    return np.random.default_rng(34993).permutation(selected).tolist()


def representation(text):
    doc = Account.parse(text)
    w = doc.body.split()
    end = doc.words.cumsum()
    # These first 47 columns do not depend on either expensive sentence representation.
    cheap = features(w, end, np.zeros((len(end), 30)), np.zeros((len(end), 12)))[:, :47].astype(
        "f2"
    )
    return doc, w, Scope.from_cues(cues(w), doc.words), cheap


def point(kind, entry, raw, n):
    code, scale = quantize(raw)
    depth = NHEAD[kind]
    a = D + 2
    mode = entry.split(".")[1]
    sel = {
        "all": np.arange(a + 2 * depth),
        "state": np.arange(a),
        "attention": np.r_[0:2, a : a + depth],
        "movement": np.r_[0:2, a + depth : a + 2 * depth],
        "weight": np.r_[0:2, a : a + 2 * depth],
    }[mode]
    out = np.zeros((n, len(sel)), dtype="f2")
    out[: len(code)] = code[:, sel] * scale[sel]
    return out


class Editor:
    def __init__(self, arm, plans):
        self.arm = arm
        if ARMS[arm][0] != "lexical" or len(ARMS[arm]) > 2:
            raise ValueError("This time trial is restricted to one encoder")
        params = load_file(checkpoint(arm))
        self.model = Model(len(params["center"]))
        self.model.load_state_dict(params)
        self.model.eval()
        self.a, self.b = [Aim(**plans[key]) for key in ("tiny", "nested")]

    @torch.inference_mode()
    def process(self, text, kind=None, raw=None, predictor=None, debug=False):
        doc, words, rule, features0 = representation(text)
        if kind is not None:
            state = point(kind, ARMS[self.arm][1], raw, len(words))
            features0 = np.column_stack([features0, state])
        x = torch.from_numpy(features0.astype("f"))[None]
        valid = torch.ones((1, len(words)), dtype=torch.bool)
        z = self.model(x, valid).sigmoid().numpy()[0]
        size = np.maximum(1.0, features0[:, 37].astype("f"))
        z[:, :, 0] *= size[:, None]
        z[:, :, 3] *= size[:, None]
        row = SimpleNamespace(rule=rule)
        tiny = extract(row, z, 0, self.a)
        short = extract(row, z, 1, self.b, tiny)
        if not set(tiny) <= set(short) or rule.omitted(tiny) or rule.omitted(short):
            raise ArithmeticError("Invalid views")
        risk = None
        if predictor is not None:
            risk = float(predictor.predict(describe(words, z, tiny, short)))
        objects = [expose(doc, ids) for ids in (tiny, short)]
        for blocks, n in zip(objects, CAPS, strict=True):
            if sum(len(e["text"].split()) for e in blocks) > n:
                raise ArithmeticError("Invalid cap")
        result = dict(arm=self.arm, quotes=objects, risk=risk)
        if debug:
            return result, z, features0
        return result


class Processor(Start):
    """Reuse the actual encoder output when a title is bought. Bill a repeated first step."""

    def __init__(self, kind):
        t = time.perf_counter()
        folder = BOOK / kind
        self.net = AutoModelForSeq2SeqLM.from_pretrained(
            folder, local_files_only=True, weights_only=True
        ).eval()
        self.body = self.net.model
        self.kind = kind
        self.prefix = getattr(self.net.config, "prefix", None) or ""
        self.start = int(self.net.generation_config.decoder_start_token_id)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(1024)
        self.features = {}
        self.heads = self.net.config.decoder_attention_heads
        self.project = (
            torch.randn(self.net.config.d_model, D, generator=torch.Generator().manual_seed(7515))
            / self.net.config.d_model**0.5
        )
        self.hooks = []
        self.full = GenerationConfig.from_pretrained(folder, local_files_only=True)
        self.full.use_cache = True
        self.greedy = copy.deepcopy(self.full)
        self.greedy.num_beams = 1
        self.greedy.early_stopping = False
        self.greedy.length_penalty = 1.0
        self.saved = None
        self.ready = time.perf_counter() - t

    def keep(self, _module, _args, states):
        self.saved = states

    def first(self, text, cache):
        self.saved = None
        self.hooks = []
        if cache:
            self.hooks.append(self.body.encoder.register_forward_hook(self.keep))
        for i, layer in enumerate(self.body.decoder.layers):
            att = layer.encoder_attn
            for key in ("q", "k", "v"):
                self.hooks.append(
                    getattr(att, key + "_proj").register_forward_hook(self.save((i, key)))
                )
            self.hooks.append(att.out_proj.register_forward_pre_hook(self.check(i)))
        try:
            return self(text)
        finally:
            self.close()
            self.hooks = []

    @torch.inference_mode()
    def generate(self, text, greedy=False, reuse=False):
        ids = self.tokenizer.encode(self.prefix + text).ids
        x = torch.tensor([ids], dtype=torch.long)
        extra = {}
        if reuse:
            if self.saved is None or self.saved.last_hidden_state.shape[1] != len(ids):
                raise ValueError("The first position has to be evaluated on this source")
            extra["encoder_outputs"] = self.saved
        self.saved = None
        out = self.net.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            generation_config=(self.greedy if greedy else self.full),
            **extra,
        )
        tokens = out[0].tolist()
        visible = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return dict(
            generated=clip(visible, CAPS[int(self.kind == "short")]),
            tokens=len(tokens) - 1,
            input_tokens=len(ids),
            fingerprint=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        )


def invoke(text, engine, action, editors, model):
    if engine.saved is not None:
        raise ValueError("Stale state")
    t = time.perf_counter()
    first = edit = copy_time = 0.0
    meta = {}
    method = f"{engine.kind}_{action}"
    first_info = {}
    if action == "lexical":
        meta = editors["lexical"].process(text)
        edit = time.perf_counter() - t
        method = "lexical"
    elif action in ("extract", "hybrid", "hybrid_greedy"):
        x, info = engine.first(text, action != "extract")
        first = time.perf_counter() - t
        first_info = {k: info[k] for k in ("encoder", "first", "field", "tokens")}
        meta = editors[engine.kind].process(text, engine.kind, x, model)
        edit = time.perf_counter() - t - first
    if action in ("beam", "greedy", "hybrid", "hybrid_greedy"):
        g = time.perf_counter()
        meta.update(engine.generate(text, "greedy" in action, "hybrid" in action))
        copy_time = time.perf_counter() - g
    # Charge materializing the visible result including its source spans.
    encoded = json.dumps(meta, ensure_ascii=False).encode()
    total = time.perf_counter() - t
    return dict(
        method=method,
        seconds=total,
        forefront=first,
        editor=edit,
        generation=copy_time,
        bytes=len(encoded),
        prefix=first_info,
        **meta,
    )


def editors_and_policies():
    c = json.loads(CONFIG.read_bytes())
    policy = json.loads(CHOICE.read_bytes())
    names = {k: c["selection"][v] for k, v in FAMILIES.items()}
    names["lexical"] = "lexical"
    readers = {k: Editor(a, c["plans"][a]) for k, a in names.items()}
    models = {k: Predictor(**policy[v]) for k, v in FAMILIES.items()}
    return readers, models


def rehearse(kind, decode):
    # For BART the effect model is already a useful full test of the feature order.
    name = "effect" if kind == "short" else "pegasus"
    texts = inputs()[0]["dev"]
    j = cohort("dev", 1)[0]
    text = texts[j][0]
    p = Processor(kind)
    raw, log = p.first(text, True)
    result = {"j": j, "tokens": log["tokens"], "loaded": p.ready}
    file = BASE / f"choice-{name}.json"
    if file.exists():
        from .first_learn import read
        from .session_data import strength

        editor = Editor(name, json.loads(file.read_bytes())["plans"])
        output, z, x = editor.process(text, kind, raw, debug=True)
        old, _, ptr, _, _ = read("dev", j // 64 * 64, name)
        ref = old[ptr[j % 64] : ptr[j % 64 + 1]]
        result.update(
            features=float(np.max(abs(ref - x))),
            raw=float(np.max(abs(strength("dev", name)[j] - z))),
            n=len(output["quotes"][0]),
        )
        assert result["features"] == 0 and result["raw"] < 1e-4
    if decode:
        t = time.perf_counter()
        one = p.generate(text, reuse=True)
        direct = p.generate(text)
        quick = p.generate(text, greedy=True)
        result.update(
            seconds=time.perf_counter() - t,
            equal=one["fingerprint"] == direct["fingerprint"],
            steps=one["tokens"],
            greedy=quick["tokens"],
        )
        assert result["equal"]
    print(result, flush=True)


def run(kind, part, per_group):
    started = time.perf_counter()
    readers, policies = editors_and_policies()
    loading = time.perf_counter() - started
    engine = Processor(kind)
    raw = inputs()[0]
    selection = cohort(part, per_group)
    TRIAL.mkdir(exist_ok=True, parents=True)
    file = TRIAL / f"{kind}-{part}-{per_group}.jsonl"
    prev = (
        {x["index"] for x in map(json.loads, file.read_text().splitlines())}
        if file.exists()
        else set()
    )
    if not prev <= set(selection):
        raise ValueError("Different client population")
    methods = ["extract", "greedy", "beam"]
    if kind == "short":
        methods.append("lexical")
    else:
        methods.extend(["hybrid", "hybrid_greedy"])
    sample = raw["dev"][0][0] if part == "test" else raw["train"][0][0]
    # Exercise the actual generation and excerpt branches on a different document.
    for mode in ["extract", "greedy"]:
        invoke(sample, engine, mode, readers, policies[kind])
    print("ready", kind, part, engine.ready, loading, flush=True)
    with file.open("a") as out:
        for i, j in enumerate(selection):
            if j in prev:
                continue
            text = raw[part][j][0]
            line = []
            order = np.random.default_rng(11941 + int(j)).permutation(methods)
            for k, action in enumerate(order.tolist()):
                rec = invoke(text, engine, action, readers, policies[kind])
                line.append(dict(index=j, order=k, load=engine.ready, readers=loading, **rec))
            print(json.dumps(dict(index=j, rows=line), ensure_ascii=False), file=out, flush=True)
            print(
                kind,
                part,
                i,
                j,
                *["%s=%.3f" % (r["method"], r["seconds"]) for r in line],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=tuple(FAMILIES))
    p.add_argument("--part", choices=("dev", "test"), default="test")
    p.add_argument("--per-group", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--decode", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.smoke:
        rehearse(a.kind, a.decode)
    else:
        run(a.kind, a.part, a.per_group)
