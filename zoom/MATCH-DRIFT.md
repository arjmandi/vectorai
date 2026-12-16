# Can we regroup the same numerical field safely?

[Original pilot](MATCH-TRIAL.md) · [Grouping law](THEORY.md#577) · [Training cohort](FOLIO-TRIAL.md)

## Why we stopped

The short interface test passed. On the first whole training story a predeclared check stopped the first attempt after timing all 43 readers and before storing the trajectory. The native and immutable controls agreed exactly. The final-layer shortcut differed by at most 0.25 on four scores. The same fitted heads with no padding and with the default grouping differed by **2.25**, past the **0.5** investigation threshold. All 18 decisions were the same in these three pairs. The fourth check was never reached. Keep the three returned rows separately. No development data or grading enters this investigation.

## Questions to settle before continuing

1. **Contents.** Run the same 512-position repeated-story reference fit on the same first training story. Compare all valid keys, values and log weights in original order for every head of every layer under all three grouping prices. Verify masked positions, the exact rotary offset and array permutations. Report the largest fitted value and the corresponding scale in the source bank. A missing, extra or altered entry blocks the pilot.
2. **Local arithmetic.** Reproduce the original grouping comparison for all 18 suffixes. On the one with greatest raw discrepancy between the no-padding and default readers, break ties by earliest occurrence. At each layer use a common hidden state from the default path. Compare the original GPU attention for each grouping to direct CPU float64 summation on the unpadded head. Evaluate the first and last positions and up to ten equally spaced interior positions per query head. Use the same rounded bias in the CPU calculation. Also evaluate GPU attention with a float32 reduction request on these same rounded inputs. Measure both error to the independent reference and differences across groupings. Check the original block trace against the isolated layer calculation.
3. **Order.** Change the physical order inside a group's attention call. Place all suffix slots first, then the retained prefix, then any padding. Compute rotary phases and causality by logical position. Every valid summand should now occupy the same index regardless of grouping. Compare direct summation, repeated runs and final scores as above. This is a new reader even when its real-arithmetic formula agrees with an earlier one.
4. **Propagation.** Run all three grouping choices with both physical orders and both arithmetic choices through the full network on every request. Use the native hidden dtype between blocks. Compare raw scores, centered scores, top letters and distributions. Where the maximum exceeds 0.5 keep the failure visible even if no choice changes. Also rerun the original layout without changing any input. Report unstable replays, if any.

## Decision rule

Keep the original default grouping as the primary reference, unconditional on these results. Retain the other two as independent timing and sensitivity measurements. For the new layout to count as invariant on this panel require **exactly equal letter logits** across all three assignments in the same dtype. Do not infer bitwise invariance on other devices or shapes. Both layouts must pass the input, ordering and float64 checks. Investigate any float32 attention error larger than $10^{-4}$ times the larger of one and the maximum absolute reference value in a layer. If the order change reduces differences, test the actual costs on the subsequent cohort.

Repeat the unchanged 43-reader menu on the four training stories only after diagnosing the cause. Save before auditing to allow inspection of failures. Log the original threshold test on all four pairs including failures. Do not select different groupings by question outcomes or pool the stopping attempt with the repeat.
