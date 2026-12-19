"""Training-only pilot of attention optimization, excluded from comparison outcomes."""

import mlx.core as mx
import numpy as np
from hidden import trajectory_path
from particles import widest
from particles_train import train

if __name__ == "__main__":
    z = np.load(trajectory_path(9, "train"))[:1024]
    for k, b, a, lr in [
        ("evolving", 256, 1.0, 0.006),
        ("evolving", 0, 1.0, 0.006),
        ("evolving", 0, 1.8, 0.012),
        ("direct", 0, 1.0, 0.006),
        ("scheduled", 0, 1.0, 0.006),
        ("frozen", 0, 1.0, 0.006),
    ]:
        print(k, b, a, lr)
        spec = widest(k, 4, 24, 8, len(z), 1169)
        fit, trace = train(
            z, spec, 1169, iterations=360, batch=b, amplitude=a, rate=lr, verbose=True
        )
        print("best", fit[0], mx.get_peak_memory())
        mx.clear_cache()
