# Precision of the preparation audit

Before fitting, the first whole-partition CPU setup terminated inside Apple's BNNS half-precision matrix multiply. A short preparation probe had passed. No study predictions, numeric logs or input archive were written by the failed run.

For this **independent preparation audit** use `python -m experiments.outside_cpu` to project the same source and question states and run the address network with float32 weights on CPU. Keep the eight-bit storage convention, original hidden inputs, saved half-precision logits, same audit pairs, model and training plan. For the actual training and live service keep the original half-precision GPU preparation. Results on CPU and GPU can differ. The processor comparison checks the algorithm within each run. It does not require the two paths to agree bitwise.
