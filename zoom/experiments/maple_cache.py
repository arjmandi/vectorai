"""Set a small idle-buffer cache for sustained training and multi-shape inference."""

import runpy
import sys

import mlx.core as mx

LIMIT = 192 * 1024**2
TASKS = ("maple_fit", "maple_check", "pine_index", "pine_fit", "pine_read", "yew_capture")


def run():
    task = sys.argv[1]
    if task not in TASKS:
        raise ValueError(task)
    sys.argv.pop(1)
    mx.set_cache_limit(LIMIT)
    print("MLX idle buffer limit", LIMIT, flush=True)
    runpy.run_module(f"experiments.{task}", run_name="__main__")


if __name__ == "__main__":
    run()
