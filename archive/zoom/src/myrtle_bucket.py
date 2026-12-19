"""Deterministic adjoint of the relative-position gather used by this reader."""

from functools import lru_cache

import mlx.core as mx

from .data import ROOT
from .guten import check


@lru_cache(maxsize=1)
def kernel():
    return mx.fast.metal_kernel(
        name="vectorai_relative_bucket_adjoint",
        input_names=["delta", "indices", "columns"],
        output_names=["result"],
        source=(ROOT / "native" / "myrtle_bucket.metal").read_text(),
        ensure_row_contiguous=True,
    )


def gather(x, indices):
    """Only for position maps monotone in the final axis, shared by every batch and head."""
    check(x.ndim == 4 and indices.shape[:3] == (1, 1, x.shape[2]))
    if mx.default_device() != mx.gpu:
        return mx.take_along_axis(x, indices, axis=-1)
    shape = x.shape

    @mx.custom_function
    def indexed(value):
        return mx.take_along_axis(value, indices, axis=-1)

    @indexed.vjp
    def pullback(primals, delta, output):
        return kernel()(
            inputs=[delta, indices, mx.array([shape[-1]], dtype=mx.int32)],
            grid=(delta.size, 1, 1),
            threadgroup=(min(256, delta.size), 1, 1),
            output_shapes=[shape],
            output_dtypes=[delta.dtype],
            init_value=0,
        )[0]

    return indexed(x)
