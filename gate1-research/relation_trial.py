"""One independently written collection per rate. Prompts are read after serialization."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from drop_data import align
from relation_design import MENU, build
from relation_head import Head
from relation_law import NEW, OLD
from relation_static import STATIC, fit, solve
from relation_write import choose
from surface_fit import CACHE, ROOT
from surface_grade import decoded
from surface_map import project
from surface_public import context, embeddings, nearest
from turn_trial import bytecheck, compare
from turn_write import sq

from common import digest, save_json, verify

COUPLED = ("repeat", "copy", "text", "field")
MEASURE = (*OLD, *NEW)
DIRECT = tuple(k for k in MEASURE if k not in COUPLED)
MODES = (*MEASURE, *STATIC)
DEST = CACHE / "relation-packets"


def bundle(shared):
    return (*shared, Head(shared[0]))


def names(scope, i, cap):
    label = f"{i:02}-{cap}"
    return ROOT / f"relation-{scope}" / (label + ".json"), DEST / scope / label


def writer(h, assets, cap):
    m, _, p, d, static, nets, public, _ = assets
    base = build(h, m, p, d, cap)
    out = {}
    for mode in MEASURE:
        out[mode] = choose(h, m, p, mode, base, public)
    for mode in STATIC:
        start = clock()
        w, c = fit(h, static, nets, mode, cap)
        y = solve(w, static, nets)
        elapsed = clock() - start
        out[mode] = w, dict(rate=c, sse=sq(y - h), pre_s=0.0, fit_s=elapsed, write_s=elapsed)
    return out


def teacher(doc, h, shared, prompts):
    m, tok, p, d, _, _, _, head = shared
    t = clock()
    u, _, _ = project(h, m, p, d)
    ids = nearest(u, d)
    coords = head.spans(tok, ids, prompts)
    elapsed = clock() - t
    row = compare(doc, tok, h, dict(ids=ids, positions=coords, first=ids, y=h))
    row["read_s"] = elapsed
    return row


def verify_row(r, source, scope, i, cap, pin, folder):
    def require(ok, message):
        if not ok:
            raise ValueError(f"{scope} {i} {cap} {message}")

    require(
        (r["i"], r["uid"], r["group"], r["n"], r["questions"])
        == (i, source["uid"], source["group"], source["n"], source["queries"]),
        "Wrong collection",
    )
    require(
        (r["scope"], r["lock"], r["cap"], r["source_bytes"]) == (scope, pin, cap, source["size"]),
        "Wrong lock or budget",
    )
    require(set(r["outcomes"]) == set(MODES), "Set of methods changed")
    for mode, v in r["outcomes"].items():
        c = v["write"]
        bytecheck(c, cap)
        info = c["rate"]
        if folder is not None:
            w = verify(folder / mode, v["sha256"]).read_bytes()
            require(
                len(w) == cap and not any(w[cap - info["padding"] :]),
                "Invalid byte count or padding",
            )
        require(
            np.isclose(v["sse"], c["sse"], rtol=1.0e-6, atol=1.0e-7),
            "Restored state differs from writer",
        )
        if mode in MEASURE:
            require(
                len(c["choices"]) == 2 * len(MENU[cap])
                and c["loss"] == min(c["choices"]) == c["choices"][c["index"]],
                "Selection changed",
            )
            require(
                (c["level"], c["gain"], c["slope"], c["profile"]) == MENU[cap][c["index"] // 2]
                and c["soft"] == bool(c["index"] % 2),
                "Wrong geometry",
            )
            require(v["calls"] == c["calls"], "Update count changed")
        else:
            require(info["quantized_bits"] + info["fill_bits"] == 8 * info["body"], "Payload bits")
        require(
            len(v["trace"]) == v["nq"] == r["questions"] and v["tokens"] == r["n"], "Wrong count"
        )
        require(v["verified"] == sum(q["verified"] for q in v["trace"]), "Wrong verification total")
        require(
            v["preserved"] + v["lost"] == r["teacher"]["verified"]
            and v["preserved"] + v["gained"] == v["verified"],
            "Teacher count",
        )
        for j, k in enumerate((48, 112, 224)):
            require(v[f"raw_{k}"] == sum(a["levels"][j] for a in v["trace"]), "Bad view total")
        for a, b in zip(v["trace"], r["teacher"]["trace"], strict=True):
            require(a["qid"] == b["qid"], "Question mismatch")
            require(
                a["verified"] == a["exact"] * a["located"] * a["correct_surface"],
                "Bad verification flag",
            )
            require(
                a["verified"] >= a["levels"][0] >= a["levels"][1] >= a["levels"][2],
                "Non-nested view",
            )
    require(
        r["selected"] == min(DIRECT, key=lambda m: r["outcomes"][m]["write"]["loss"]),
        "Wrong selector",
    )


def grade_sample(doc, tok, out, teacher, stats):
    same = 0
    diff = 0
    examples = {}
    for q, t in zip(stats["trace"], teacher["trace"], strict=True):
        if not t["verified"]:
            continue
        a, b = t["range"]
        i, j = q["range"]
        if q["verified"]:
            same += 1
        else:
            diff += 1
            if "failure" not in examples:
                examples["failure"] = dict(
                    qid=q["qid"],
                    truth=decoded(tok, doc.ids[a:b])[:45],
                    at_source=decoded(tok, out["ids"][a:b])[:45],
                    guessed=decoded(tok, out["ids"][i:j])[:45],
                )
    assert same == stats["preserved"] and diff == stats["lost"]
    return examples


def measure(scope, i, cap, source, raw, assets, worker, pin):
    m, tok, *_ = assets
    start = clock()
    path, folder = names(scope, i, cap)
    folder.mkdir(parents=True, exist_ok=True)
    t = clock()
    h = context(m, embeddings(m)[raw.ids])
    encoded = clock() - t
    outcomes = {}
    for mode, (w, c) in writer(h, assets, cap).items():
        bytecheck(c, cap)
        assert len(w) == cap
        dest = folder / mode
        dest.write_bytes(w)
        outcomes[mode] = dict(sha256=digest(dest), write=c)
    selected = min(DIRECT, key=lambda k: outcomes[k]["write"]["loss"])
    doc = align(tok, raw)
    prompts = [q["question"] for q in doc.question_rows]
    ceiling = teacher(doc, h, assets, prompts)
    for mode, record in outcomes.items():
        w = verify(folder / mode, record["sha256"]).read_bytes()
        t = clock()
        out = worker.ask(w, prompts)
        wall = clock() - t
        stats = compare(doc, tok, h, out, ceiling)
        record.update(stats)
        record.update(grade_sample(doc, tok, out, ceiling, stats))
        record.update({k: float(out[k]) for k in ("read_s", "solve_s", "lex_s", "qa_s")})
        record.update(
            wall_s=wall,
            calls=int(out["calls"]),
            peak=int(out["peak"]),
            peak_mlx=int(out["peak_mlx"]),
        )
        if scope == "dev":
            print(
                i,
                cap,
                mode,
                stats["top1"],
                stats["verified"],
                stats["raw_48"],
                round(wall, 2),
                flush=True,
            )
    r = dict(
        scope=scope,
        i=i,
        uid=doc.uid,
        n=len(h),
        cap=cap,
        source_bytes=len(doc.text.encode()),
        group=doc.group,
        questions=len(prompts),
        encoded_s=encoded,
        lock=pin,
        target=hashlib.sha256(h.tobytes()).hexdigest(),
        energy=sq(h),
        center=sq(h - h.mean(0, dtype="f8")),
        teacher=ceiling,
        selected=selected,
        outcomes=outcomes,
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        writer_peak_mlx=assets[-1].peak(),
        elapsed_s=clock() - start,
    )
    verify_row(r, source, scope, i, cap, pin, folder)
    save_json(path, r)
    return r


def checked(path, source, scope, i, cap, pin, folder):
    data = json.loads(path.read_text())
    verify_row(data, source, scope, i, cap, pin, folder)
    return data


def main():
    from relation_assets import shared
    from relation_blocks import collection
    from relation_isolate import worker

    assets = bundle(shared())
    sets, spec = collection(assets[1])
    with worker(complete=True) as client:
        for i, cap in [(0, 2048), (1, 1792)]:
            measure(
                "dev", i, cap, spec["dev"]["rows"][i], sets["dev"][i], assets, client, "development"
            )


if __name__ == "__main__":
    main()
