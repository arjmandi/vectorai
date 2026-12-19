"""Select the emitted property fields needed by multiple readouts without discarding positions."""

import sys
from time import perf_counter

import numpy as np

from src.fact_codec import RELATIONS
from src.fact_index import Archive, Slice

from .common import write
from .fact_data import WORK
from .fact_roster import stream


def codec(name):
    return WORK / f"{name}-source.npz"


def encoded(name, model):
    return WORK / f"{name}-{model}.npy"


def trained(method, threads, compile_table=False):
    import torch
    from safetensors.torch import load_file

    from src.fact_model import Writer

    torch.set_num_threads(threads)
    mode, epoch = method.split("-")
    if mode in ("line", "span") and int(epoch) in (1, 2, 3):
        model = Writer().initial()
        checkpoint = WORK / f"fact_{mode}_6_512_{int(epoch)}.safetensors"
    elif mode in ("flow64", "local64", "flow128", "local128") and int(epoch) in (1, 2, 3, 4):
        from src.flow_model import Flow

        width, depth = (64, 4) if mode.endswith("64") else (128, 6)
        name = mode.removesuffix(str(width))
        checkpoint = WORK / f"{name}_{width}_{depth}_1856_{int(epoch)}.safetensors"
        model = Flow(width, depth, name).initial()
    else:
        raise ValueError("Check request")
    absent, extra = model.load_state_dict(load_file(checkpoint), strict=False)
    if extra or absent != ["words.weight"]:
        raise KeyError("Unexpected checkpoint")
    model.eval()
    if compile_table and hasattr(model, "compile_table"):
        model.compile_table()
    return model


def predictor(method, threads):
    import torch

    model = trained(method, threads)

    @torch.inference_mode()
    def predict(ids, flags):
        x, y = torch.from_numpy(ids.astype("l")), torch.from_numpy(flags.astype("l"))
        return model(x, y).numpy()

    return predict


def replay(name, model, data=None):
    if data is None:
        data = Archive.open(codec(name))
    return Slice(data, np.load(encoded(name, model), mmap_mode="r"))


def execute(method, names, threads=2):
    if method != "prepare":
        predict = predictor(method, threads)
    for name in names:
        start = perf_counter()
        if method == "prepare":
            data = Archive.from_sources(stream(name, "sources"))
            data.store(codec(name))
            counts = dict(
                sources=len(data.names),
                fields=len(data.roles),
                total=len(data.names) * len(RELATIONS),
                tokens=len(data.data.ids),
                maximum=int(np.diff(data.ptr).max()),
                capped=int((np.diff(data.ptr) == 512).sum()),
                bytes=codec(name).stat().st_size,
                full_bytes=len(data.data.ids) * 8 * len(RELATIONS),
                slice_bytes=int(data.offsets()[-1]) * 8,
            )
        else:
            data = Archive.open(codec(name))
            ready = perf_counter()
            count = [0]

            def note(i, size, now=ready, total=count, use=name):
                total[0] += size
                if i % 200 == 0:
                    print(use, method, i, total[0], round(perf_counter() - now, 3), flush=True)

            out = Slice.write(data, predict, progress=note)
            stop = perf_counter()
            target = encoded(name, method)
            tmp = target.with_suffix(".temporary.npy")
            np.save(tmp, out.scores)
            tmp.replace(target)
            counts = dict(
                sources=len(data.names),
                tokens=len(data.data.ids),
                padded=count[0],
                compute=stop - ready,
                bytes=target.stat().st_size,
                threads=threads,
                path=target.name,
            )
        record = dict(name=name, method=method, **counts, seconds=perf_counter() - start)
        print(record, flush=True)
        write(f"fact_{name}_{method.replace('-', '_')}_writer", [record])


if __name__ == "__main__":
    execute(sys.argv[1], sys.argv[2:])
