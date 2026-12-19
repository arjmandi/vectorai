"""Development study of the geometry of the continuous sign planes."""

import json
from time import perf_counter as clock

import numpy as np
from drop_ceiling import DEV
from drop_data import split
from drop_pilot import capacity
from qa_rate import combine
from surface_field import local
from surface_fit import BANK, MODEL, PIN, ROOT, checked
from surface_public import directions, lookup
from surface_regions import load
from surface_wire import pack, unpack

from common import save_json, verify


def inputs():
    from safetensors import safe_open

    tok = checked()
    with np.load(verify(BANK, json.loads(PIN.read_text())["sha256"]), allow_pickle=False) as t:
        p = {**dict(t), **load()}
    with safe_open(str(MODEL / "model.safetensors"), framework="np") as f:
        d = lookup(f.get_tensor("roberta.embeddings.word_embeddings.weight"), p["center"])
    return tok, p, d


def prepared(tok):
    index = json.loads((ROOT / "drop-ceiling.json").read_text())
    rows = []
    for i, doc in enumerate(split(tok)[0]["dev"]):
        assert index[i]["uid"] == doc.uid
        dest = verify(DEV / f"{i:02}.npz", index[i]["dev_cache"])
        with np.load(dest, allow_pickle=False) as dat:
            rows.append((doc, dict(dat)))
    return rows


def angles(p, d, ridge):
    """Whiten highly correlated directions, using public vectors only."""
    if ridge is None:
        return p
    groups = p["groups"]
    basis = np.empty_like(p["basis"])
    expected = np.empty_like(p["expected"])
    width = groups.shape[1]
    eye = np.eye(width)
    for start in range(0, len(groups), 16):
        j = slice(start, start + 16)
        v = d[groups[j]]
        gram = v @ v.transpose(0, 2, 1)
        valid = p["valid"][j, :, None]
        raw = np.linalg.solve(gram + ridge * eye, p["basis"][j].astype(float)) * valid
        # The mean score is a nuisance direction.
        response = gram @ raw
        sd = np.sqrt((response**2).sum(1, keepdims=True) / valid.sum(1, keepdims=True))
        basis[j] = raw / np.maximum(sd, 1.0e-6)
        expected[j] = response / np.maximum(sd, 1.0e-6)
    return dict(p, basis=basis, expected=expected)


def calibrate(p, scale):
    result = combine(p)
    prob = 1.0 / (1.0 + np.exp(-scale * p["expected"].astype(float)))
    prop = np.clip(np.rint(prob * 256), 1, 255).astype("i2")
    result["prop"] = prop
    return result


def responses(g, u, d, p):
    score = []
    for i in range(0, len(g), 64):
        group = g[i : i + 64]
        z = np.einsum("nd,nkd->nk", u[i : i + 64], d[p["groups"][group]])
        score.append(np.einsum("ni,nik->nk", z, p["basis"][group]))
    return np.concatenate(score)


def count(g, x, p, doc, cap):
    w, cost = pack(g, x, p, cap)
    packet = unpack(w, p)
    signs = packet["signs"]
    truth = doc.ids
    required = p["groups"][g] == truth[:, None]
    assert required.any(1).all()
    active = signs != 0
    known = (p["expected"][g] >= 0) == (signs > 0)[:, None, :]
    identical = (known | ~active[:, None, :]).all(2) & p["valid"][g]
    same = np.any(required & identical, axis=1)
    info = dict(
        slots=int(active.sum()),
        uncertain=int((same & (identical.sum(1) > 1)).sum()),
        noisy=int((~same).sum()),
        maximum=int(cost["maximum"]),
        unused=int(cost["padding"]),
    )
    for slope in (3.0, 6.0, 12.0):
        scores = local(p, g, signs, slope)
        idx = np.argsort(-scores, axis=1, kind="stable")
        flag = np.take_along_axis(required, idx, axis=1)
        info[f"one_{slope:g}"] = int(flag[:, 0].sum())
        info[f"two_{slope:g}"] = int(flag[:, :2].sum())
    return info


def main():
    tok, p, d = inputs()
    cases = prepared(tok)
    m = {}
    print(len(cases), sum(len(doc.ids) for doc, _ in cases), flush=True)
    for ridge in (None, 1.0, 0.25, 0.04):
        t = clock()
        pp = angles(p, d, ridge)
        for blend in (0.35, 0.0):
            a = clock()
            source = []
            for doc, z in cases:
                g = z["g"]
                u = z["u"] if blend else directions(z["h"], p)
                x = responses(g, u, d, pp)
                if ridge is None and blend:
                    np.testing.assert_array_equal(x, z["x"])
                source.append((doc, g, x))
            for scale in (3.0, 6.0):
                q = calibrate(pp, scale)
                rec = m[f"{ridge}-{blend}-{scale}"] = {}
                for b in (13, 16, 2048):
                    rows = [count(g, x, q, doc, capacity(len(g), b)) for doc, g, x in source]
                    counts = {k: sum(r[k] for r in rows) for k in rows[0] if k != "maximum"}
                    rec[str(b)] = dict(counts=counts, rows=rows)
                    print(
                        ridge,
                        blend,
                        scale,
                        b,
                        counts["uncertain"],
                        counts["noisy"],
                        *(counts[f"one_{k}"] for k in (3, 6, 12)),
                        counts["two_6"],
                        round(clock() - a, 2),
                        flush=True,
                    )
                rec["elapsed_s"] = clock() - t
    save_json(ROOT / "drop-planes.json", m)


if __name__ == "__main__":
    main()
