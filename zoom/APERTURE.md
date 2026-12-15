# Can we afford to read the first passage?

The direct policy within one point of exhaustive answer F1 and located source accuracy took 139.56 s, including setup, for 10,000 questions. A factor of two on this machine would require 69.78 s in that run. Even one passage per request already took 72.10 s. The first attempt to move eight lower QA layers into a cache lost too much quality. The new proposal is to predict *where the answer could be*, ask a full-depth reader to inspect a small interval, and charge for widening or discarding a mistaken forecast.

## Scientific test

Let the answer inside an address be a latent interval. For each question and up to eight competitive addresses, learn a distribution over locations using BGE question and source states already produced during retrieval. Store only a small projection or quantized states. Estimate how much posterior mass any contiguous window would retain, and charge its true token size. Test against a central interval, literal query overlap, top-one prior, a standard direct reader and corresponding window and adaptive controls. A bound on missed estimated mass is a decision criterion. Its calibration on unseen data determines its meaning. High center coverage need not mean that the answering model has the context it needs.

## Protocol

Fit only on the existing fit, spare, extra and stress SQuAD training article blocks. Use the existing tune and check training panels for engineering and decisions. The development questions, the workload, and the previous aggregate answers are already known. Do not select policies based on the new development scores. Use the same comparison thresholds, same uncached 10,000 different requests, shared query batching and stage costs including the write. Distinguish the strict result from the one-point envelope. Any new direct comparator meeting the quality threshold replaces the denominator if faster. Confirm alignment of the two tokenizers. Truncated or unrecoverable gold spans count as misses.

Check how the output changes when viewing 32, 48, 64, 96 or more context tokens. Allow adaptive width, a direct confidence test and adaptive passage count. Preserve exact text, including original character offsets. Also test a second candidate without rerouting and a wider verification pass if expansion is useful. Compare actual end-to-end times only after a quality screen. A promising estimated speed based on token counts alone is insufficient. Report storage in addition to shared weights and train time.
