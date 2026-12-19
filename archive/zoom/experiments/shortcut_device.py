"""Independent PyTorch vs MLX comparison of student weights, repaired windows and costs."""

import json
import sys
from copy import copy

import mlx.core as mx
import numpy as np
import torch
from safetensors.torch import load_file

from src.focus_path import Focus, pack
from src.net import Net
from src.repair_cost import Gate
from src.shortcut_device import Compact, student

from .common import write
from .focus_check import Ordered
from .focus_cpu import Reference
from .focus_device import check
from .shortcut_choose import SELECT
from .shortcut_plan import DIR


@torch.inference_mode()
def trial(device, smoke=False):
    fast = device == "gpu"
    mx.set_default_device(mx.gpu if fast else mx.cpu)
    torch.set_num_threads(2)
    net = Net("reader", mx.float16 if fast else mx.float32)
    ref = Reference()
    scene = Ordered(128, take=1)
    *_, work, log = scene.batches[0]
    table = np.argsort([len(w[0]) for w in work])
    use = table[np.linspace(0, len(table) - 1, 32, dtype=int)]
    batch = pack([work[j] for j in use], [log[j] for j in use], Focus())

    def forward(w, layers):
        # Plain PyTorch forward, no MLX arrays and no compact output trick.
        import torch.nn.functional as F

        inp = torch.as_tensor(batch.ids).long()
        ty = torch.as_tensor(batch.types).long()
        x = (
            w["embeddings.word_embeddings.weight"][inp]
            + w["embeddings.token_type_embeddings.weight"][ty]
        )
        x = x + w["embeddings.position_embeddings.weight"][: x.shape[1]]
        obj = copy(ref)
        obj.w = w
        x = obj.norm(x, "embeddings.LayerNorm")
        for i in range(layers):
            pre = f"encoder.layer.{i}."
            q, k, v = [
                a.reshape(len(x), x.shape[1], 12, 32).transpose(1, 2)
                for a in obj.linear(x, pre + "attention.self.qkv").chunk(3, -1)
            ]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=inp[:, None, None, :] != 0)
            x = obj.finish(x, y, pre)
        return obj.linear(x, "qa_outputs").numpy()

    teacher = forward(ref.w, 12)
    rows = []
    specs = (
        [dict(name="shortcut_6_plain", size=6)]
        if smoke
        else json.loads(SELECT.read_bytes())["rows"]
    )
    for spec in specs:
        tag = spec["name"]
        p = DIR / (tag + ".safetensors")
        model = student(net, p, spec["size"])
        expected = forward(dict(ref.w, **load_file(p)), spec["size"])
        new = model.predict(batch.ids, batch.types)
        test = check(batch.regions, expected, new, tag, fast)
        from src.address_kernel import kernel

        dec = kernel().decode(new, batch.regions, 30)
        for rule in (Gate("never"), Gate("strength", 6.0, 1.0), Gate("always")):
            comp = Compact(net, model, rule)
            got = comp(batch, True)
            used = rule.repair(dec)
            truth = np.where(used[:, None, None], teacher, expected)
            result = check(batch.regions, truth, got, tag, fast)
            cnt = comp.price
            assert cnt["student_tokens"] == batch.paid
            assert cnt["new_pairs"] == used.sum()
            assert cnt["new_tokens"] == sum(batch.regions[used, 2] + 1)
            assert cnt["padded"] == batch.ids.shape[1] * (len(used) + used.sum())
            if not fast and result["changed"]:
                raise ArithmeticError(result)
            rows.append(
                dict(
                    **result,
                    student=test["worst"],
                    rule=rule.kind,
                    new_tokens=cnt["new_tokens"],
                    tokens=batch.paid,
                    teacher=cnt["new_pairs"],
                    device=device,
                )
            )
        print(tag, round(test["worst"], 6), test["changed"], flush=True)
    write("shortcut_device_" + ("smoke" if smoke else device), rows)


if __name__ == "__main__":
    trial(sys.argv[1], "smoke" in sys.argv)
