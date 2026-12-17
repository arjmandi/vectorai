"""Train four predictors per excluded work on earlier works' observed outcomes."""

import sys
from hashlib import sha256
from time import perf_counter as clock

import numpy as np
from catboost import CatBoostRegressor

from src.lily_model import TASKS, check, fit, tasks
from src.velocity_store import ROOT, check_seals
from src.voice_encoder import digest

from .common import write
from .damage_inputs import records
from .jury_fit import truth
from .lily_prepare import HOME, read


def reg(kind):
    return CatBoostRegressor(
        loss_function="MultiRMSE" if kind == "moment" else "RMSE",
        random_seed=670357,
        iterations=112,
        depth=5,
        learning_rate=0.075,
        l2_leaf_reg=6,
        border_count=64,
        bootstrap_type="No",
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )


def artifact(panel):
    return HOME / (panel + "-fit.npz")


def restore(panel, data):
    check_seals("LILY-FIT-CODE", "LILY-" + panel.upper() + "-FITTED")
    (meta,) = records("lily_" + panel + "_models")
    check(meta["sha"] == digest(artifact(panel)) and meta["panel"] == panel)
    logs = list(records("lily_" + panel + "_folds"))
    with np.load(artifact(panel)) as a:
        check(set(a) == {"ids", *TASKS} and np.array_equal(a["ids"], data["ids"]))
        out = {k: a[k] for k in TASKS}
    h = data["question"]
    w = data["ids"][h] // 100000
    token = np.repeat(w, data["mask"])
    books = dict(
        moment=token, membership=token, length=w[data["mask"] > 0], direct=np.repeat(w, data["n"])
    )
    check(len(logs) == len({(r["task"], int(r["book"])) for r in logs}) == 19 * len(TASKS))
    for row in logs:
        k = row["task"]
        b = int(row["book"])
        v = out[k][books[k] == b]
        check(row["panel"] == panel and len(v) == int(row["test"]) and len(v) > 0)
        check(np.isfinite(v).all() and sha256(v.tobytes()).hexdigest() == row["digest"])
    return out


def run(panel):
    start = clock()
    seals = (
        "LILY-PLAN",
        "LILY-FIT",
        "LILY-FIT-CODE",
        "LILY-ARRAYS-" + panel.upper(),
        "LILY-PREP-CODE",
        "LILY-MATH-CODE",
        "JURY-FIT-CODE",
        "JURY-RESULTS",
    )
    check_seals(*seals)
    signature = sha256(b"".join((ROOT / (k + ".sha256")).read_bytes() for k in seals)).hexdigest()
    d = read(panel)
    bank = tasks(d, truth(panel, d["ids"]))
    books = np.unique(d["ids"] // 100000)
    check(len(books) == 19 and all(np.array_equal(books, np.unique(a[3])) for a in bank.values()))
    out = {k: np.full(a[1].shape, np.nan) for k, a in bank.items()}
    info = []
    for b in books:
        for k in TASKS:
            t = clock()
            x, y, w, g = bank[k]
            saved = HOME / (panel + "-" + signature + "-" + str(b) + "-" + k + ".npz")
            if not saved.exists():
                model = reg(k)
                indices, z = fit(bank[k], b, model)
                check(model.tree_count_ == 112)
                del model
                path = saved.with_suffix(".writing.npz")
                np.savez(
                    path,
                    v=z,
                    indices=indices,
                    seconds=clock() - t,
                    digest=sha256(z.tobytes()).hexdigest(),
                )
                path.replace(saved)
            with np.load(saved) as f:
                indices = f["indices"]
                z = f["v"]
                seconds = float(f["seconds"])
                sig = str(f["digest"])
            check(np.all(np.isnan(out[k][indices])) and np.array_equal(indices, g == b))
            check(
                sig == sha256(z.tobytes()).hexdigest() and z.shape == (indices.sum(), *y.shape[1:])
            )
            out[k][indices] = z
            info.append(
                dict(
                    panel=panel,
                    book=int(b),
                    task=k,
                    train=int((~indices).sum()),
                    test=int(indices.sum()),
                    columns=x.shape[1],
                    dimensions=1 if y.ndim == 1 else y.shape[1],
                    train_share=float(w[~indices].sum()),
                    seconds=seconds,
                    digest=sig,
                )
            )
            print(
                panel,
                b,
                k,
                int(indices.sum()),
                round(seconds, 2),
                round(clock() - start, 1),
                flush=True,
            )
    check(all(np.isfinite(a).all() for a in out.values()))
    np.savez(artifact(panel), ids=d["ids"], **out)
    write("lily_" + panel + "_folds", info)
    write(
        "lily_" + panel + "_models",
        [
            dict(
                panel=panel,
                models=len(info),
                bytes=artifact(panel).stat().st_size,
                sha=digest(artifact(panel)),
                elapsed=clock() - start,
                seconds=sum(r["seconds"] for r in info),
            )
        ],
    )
    print("verified", panel, len(info), round(clock() - start, 2))


if __name__ == "__main__":
    run(sys.argv[1])
