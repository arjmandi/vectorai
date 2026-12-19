"""Compare the numerical back end against standard Hugging Face/Sentence Transformers."""

import csv

import mlx.core as mx
import numpy as np
import orjson

from src.net import CACHE, RESULTS, Net, late_vectors


def main():
    docs = orjson.loads((CACHE / "train.json").read_bytes())["data"][0]["paragraphs"][:10]
    pairs = [(r["qas"][0]["question"], r["context"]) for r in docs]
    all_rows = []
    for name in ["bge", "reader", "roberta", "msmarco", "ettin", "colbert", "ettin400"]:
        for dtype in [mx.float32, mx.float16]:
            m = Net(name, dtype)
            token_errors = 0
            if name in ["ettin", "ettin400"]:
                y = m.batch(pairs)
                x = np.load(CACHE / (name + "-ref.npy"))
            elif name == "colbert":
                q = late_vectors(m, [a for a, _ in pairs], True)
                d = late_vectors(m, [b for _, b in pairs])
                x = np.load(CACHE / "colbert-ref.npy")
                y = np.stack([(q @ v.T).max(2).sum(1) for v in d], axis=1)
                print(x[:2, :2], y[:2, :2])
            else:
                ref = np.load(CACHE / (name + "-ref.npz"))
                x = ref["output"]
                mask = ref["attention_mask"].astype(bool)
                ids = ref["input_ids"].astype(np.int32)
                ty = ref["token_type_ids"].astype(np.int32) if "token_type_ids" in ref else None
                y = m.predict(ids, ty, mask)
                for i, rec in enumerate(m.t.encode_batch(pairs)):
                    token_errors += int(rec.ids != ids[i, mask[i]].tolist())
                if x.ndim == 3:
                    x, y = x[mask], y[mask]
            dif = np.abs(x - y)
            res = dict(
                name=name,
                dtype=str(dtype).split(".")[-1],
                n=len(pairs),
                max_diff=float(dif.max()),
                mean_diff=float(dif.mean()),
                relative=float(np.linalg.norm(dif) / np.linalg.norm(x)),
                mismatched_tokenizations=token_errors
                if name not in ["ettin", "ettin400", "colbert"]
                else "",
            )
            print(res, flush=True)
            all_rows.append(res)
            del m
            mx.clear_cache()
    with (RESULTS / "parity.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0])
        w.writeheader()
        w.writerows(all_rows)


if __name__ == "__main__":
    main()
