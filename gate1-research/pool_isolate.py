"""Isolated worker for the new field. Reuse the same frozen public assets."""

from contextlib import contextmanager

import surface_isolate


@contextmanager
def worker(modules=(), entry="pool_reader"):
    old = surface_isolate.PUBLIC, surface_isolate.ENTRY
    try:
        extra = ("selective_wire", "pool_wire", "pool_field", "pool_reader")
        surface_isolate.PUBLIC = (*old[0], *extra, *modules)
        surface_isolate.ENTRY = f'import sys;sys.path.insert(0,".");import {entry};{entry}.main()'
        with surface_isolate.worker() as client:
            yield client
    finally:
        surface_isolate.PUBLIC, surface_isolate.ENTRY = old
