"""Same optimizer and arithmetic as the original entry point. Limit idle GPU buffers."""

import argparse

import mlx.core as mx

from src.outside_data import HOME

from .outside_fit import ORDER, fit

LIMIT = 192 * 1024**2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=ORDER)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(LIMIT)
    HOME.mkdir(exist_ok=True, parents=True)
    print("cache", LIMIT, flush=True)
    fit(args.kind, args.pilot)


if __name__ == "__main__":
    main()
