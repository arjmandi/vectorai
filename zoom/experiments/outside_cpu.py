"""Independent first-partition audit, using float32 address projections on CPU."""

import mlx.core as mx

from src.aperture import Head
from src.data import OUT
from src.edge_data import digest
from src.outside_data import HOME

from .common import write
from .outside_prepare import HEAD, produce

if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    HOME.mkdir(parents=True, exist_ok=True)
    if digest(OUT / "aperture-main.safetensors") != HEAD:
        raise ValueError("Check frozen address head")
    reference = Head(dtype=mx.float32)
    result = produce("fit", reference, cpu=True)
    print(result, flush=True)
    write("outside_inputs_cpu", [result])
