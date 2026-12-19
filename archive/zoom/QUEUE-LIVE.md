# Can the new queue halve total answering time?

[Three goals](PROTOCOL.md) · [Earlier end-to-end comparison](evidence/COURIER.md) · [One-read result](evidence/CONDUIT.md) · [Scheduling](evidence/RELEASE.md) · [Numerical proposal](FAST-QUOTE.md)

## Target and evidence boundary

Run the system on a machine that has the shared models installed and warm. Give it a new collection and 10,000 different requests. Include building and reopening the index once, computing the first proposal when required, scoring all offers, retrieval, model calls, verification and formatting the quoted text and source offsets. Compare total synchronized time, answer quality and work on **the same device**. Measure model preparation and rehearsal separately. Store each reply privately for a later independent grade. Recompute the question encoding, retrieval, decisions, neural readings and output for every service, including repetitions.

Use the three [original panels](experiments/recovery_panels.py) and the [earlier request order](experiments/courier_live.py). The development and evaluation measurements of previous readers are known. Any improvement is a result on familiar panels. Neither the frozen models nor the operating points are tuned on this timing run. The separate [distribution change test](SQUADSHIFTS.md) has different question counts. It cannot certify the 10,000-request cost target.

## Reader and competitors

All new methods use the frozen retrieval ranking and up to eight candidates. Build one index of each required kind, charge its full measured preparation to every user of that index and discard the temporary index after serving the entire panel. Compute the locator and the auxiliary 64-coordinate projection in one document pass for services needing both. Retrieve in blocks of 128, segment full reads by sorted length with at most 32 per model batch and round up to multiples of eight. Limit a paid input to 384 tokens. No per-request answer is reused across methods.

| Service | Choice |
|---|---|
| `queue`, primary | A single exchange, all 114 features, the original one-read budget and protected vote. Use the two-fifths schedule and its final certificate. If extra queries are needed for correction, execute and charge all of them. |
| `bound` | Same, with guaranteed release using the optimistic bound. |
| `length` | Same, with the older rule using remaining chain lengths. |
| `independent` | `lift_trade_3_4_0_buffer`, a strong independent reader requiring no extra proposal. It passed the earlier pooled four uncertainty checks at 1.076 full reads. |
| `vote` | `lift_trade_3_0_1_buffer`, the earlier primary, with a different posterior and final vote. |
| `selective` | `one_equilibrium_probability_hybrid_buffer`, which obtains an additional proposal only for some requests. |
| `one` | `word_fixed_field_0_0_0_1`, the best fixed one-read F1 on the earlier pooled queues. |
| `mixture` | The [five active fixed choices](results/conduit_shares.csv) of the certified pooled minimum. Use the pooled shares and deterministic independent pseudorandom numbers assigned by request position. The mixture was selected using answers on these panels. The realized grade and work can differ from their earlier expectations. |
| `earlier` | `need_direct_protected`, the earlier competitive service at 320 tokens per question, using its original 128-question blocks. |
| `eight` | All eight candidates with the original retrieval prior and answer evidence. No locator or auxiliary document codes. |

The primary queue can see the full list of current requests. The two independent readers apply no coordination and may batch all current purchases. Allow the fixed schedules to combine their known purchases. Use the same price models as in the earlier trials. For quotation inference choose the faster **binary32** implementation of the two MLX solvers in the independent 3,072-request device check, provided the numerical checks pass. Use the same solver on the selective proposal. Use the fast moving sums. Do not select by evaluation quality. Keep every changed word and charge from differences in arithmetic. A certificate concerns a fixed set of possible responses. It does not force the model to produce the same numerical answer in differently padded batches.

## Measurements and interpretation

Run a short interface rehearsal on a design collection first. For each timed panel, warm each service on the 16 separate end-of-list requests. Use seed 178537 plus the one-based panel number to shuffle services. Run each once and repeat the primary, the guaranteed bound, the independent reader and the selective proposal in reversed relative order. Charge the same index to each repetition. Use the mean total for repeated measurements and retain their individual results. Record the full call count, padded and unpadded tokens, synchronization and the output fingerprint. Keep common model loading and warmup out of the steady-service number. Report the cost including collection preparation. Keep the 10,000-request results separate from any extrapolation.

Grade with the earlier normalized F1, correct paragraph and the two difficult groups. Each group consists of requests whose annotated source is among the eight, at rank four or worse by retrieval or by locator respectively. Require all four changes against the live eight-reader to be at least −1 point at the pooled mean. Compare timing against **the fastest qualifying comparator**, including the other adaptive readers. Also show the subject's comparison against eight reads, and its timing against the fastest alternative if unqualified. A twofold reduction means at most half the elapsed time. The two scheduling implementations of the very same queue are implementation checks. Show them separately too.

Report all panel-level and pooled scores, paired answer differences and article resampling diagnostics on the delivered replies. Those diagnostics hold the live decisions fixed. The previous fully reallocated bootstrap is a separate test. The services can have identical average work and still answer different questions. Verify repeated physical deliveries independently, including any differing purchase counts, source positions and paid responses. Preserve implementation problems or failed targets in the record.
