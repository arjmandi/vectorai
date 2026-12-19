# Keep unused buffers small

After the four eight-update trials, the first uninterrupted training attempt for `decay` was stopped before the first 200-update progress marker. The operating system reported a physical footprint of 11.3 GB even though MLX had reported just 2.44 GB of peak active memory at step twenty. The many minibatch shapes can retain substantial unused device buffers. No checkpoint from that attempt was used.

Use the [limited launcher](experiments/outside_limited.py) to set the MLX cache limit to 192 MiB, then enter the exact same training function from step one. Apply it to all four full runs. Keep the unmodified optimizer, effective batch, seed, draw order, weights, data and selection rule. Compare the logged values for steps 1, 5 and 20. The limit concerns cached buffers. It does not cap total RAM or change the number of network operations.
