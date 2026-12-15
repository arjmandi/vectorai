"""Additional cached-layer reader under the same end-to-end live harness."""

import argparse
import json

from src.data import CACHE, OUT
from src.library import Reader
from src.net import Net
from src.split import SplitReader, load, prepare, restore_weights, store

from .live import run, sync


def add_split(args):
    def create(name, source, common, enc):
        net = Net("reader")
        checkpoint = CACHE / f"student-{args.tag}.safetensors"
        restore_weights(net, checkpoint, args.cut, args.anchor)
        out = CACHE / (name + ".vzs")
        # Shared checkpoint loading is common model setup. Charge the document cache in full.
        a = sync()
        block = prepare(
            net, source, "doc", args.cut, args.anchor, bits=16, batch=args.batch, keep_ids=False
        )
        store(block, out, args.bits, args.cut, args.anchor)
        del block
        b = sync()
        contents, cut, anchor = load(out)
        s = SplitReader(net, contents, cut, anchor)
        r = Reader(CACHE / (name + "-hybrid.vzm"), enc, s)
        path = OUT / f"splice_{args.tag}_{args.bits}.json"
        if path.exists():
            r.params.update({"fit-" + k: v for k, v in json.loads(path.read_text()).items()})
        c = sync()
        info = dict(common)
        info.update(
            index="split",
            archive_bytes=common["archive_bytes"] + out.stat().st_size,
            write_s=common["write_s"] + b - a,
            load_s=c - b,
            shared_weights=common["shared_weights"] + checkpoint.stat().st_size,
        )
        return r, info

    return create


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="d8")
    p.add_argument("--cut", type=int, default=8)
    p.add_argument("--bits", type=int, default=8)
    p.add_argument("--anchor", default="short")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--name", default="splice_live")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument(
        "--methods",
        nargs="+",
        default=[
            "fixed8",
            "dual-1.5",
            "two-1.5",
            "two-1.7",
            "split-fixed1",
            "split-fixed4",
            "split-fixed8",
            "split-two-1.7",
            "split-fit-two-1.8",
            "split-fit-dual-1.8",
        ],
    )
    args = p.parse_args()
    run(args.n, args.block, args.methods, args.name, batch=args.batch, extension=add_split(args))
