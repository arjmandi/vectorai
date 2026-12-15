"""Independent check of the starting encoder against the local Transformers model."""

import numpy as np
import torch

from src.data import CACHE
from src.fact_model import Writer

from .common import write
from .fact_fit import Library


def verify():
    from transformers import BertModel

    torch.set_num_threads(2)
    torch.manual_seed(1952)
    model = Writer().initial().eval()
    official = BertModel.from_pretrained(
        CACHE / "msmarco",
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        attn_implementation="eager",
    ).eval()
    info = Library("probe")
    table = []
    with torch.inference_mode():
        for i, docs in enumerate(info.plan(18961, 2048, limit=96, shuffle=False)):
            a = info.gather(docs)
            y = official(
                input_ids=a.ids,
                attention_mask=(a.shape > 0).long(),
                token_type_ids=(a.shape > 1).long(),
            ).last_hidden_state
            z = model.encode(a.ids, a.shape)
            mask = a.shape > 0
            error = (y - z)[mask].abs()
            score = torch.nn.functional.cosine_similarity(y[mask], z[mask], dim=-1)
            rec = dict(
                batch=i,
                n=len(docs),
                rows=int(mask.sum()),
                length=a.shape.shape[1],
                max_error=float(error.max()),
                mean_error=float(error.mean()),
                min_cos=float(score.min()),
            )
            if rec["max_error"] > 1e-4 or rec["min_cos"] < 0.99999:
                raise ArithmeticError(rec)
            table.append(rec)
    print("maximum", np.max([t["max_error"] for t in table]), "rows", sum(t["rows"] for t in table))
    write("fact_encoder_parity", table)


if __name__ == "__main__":
    verify()
