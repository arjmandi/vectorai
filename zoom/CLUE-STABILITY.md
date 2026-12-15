# Can refinement ever fix the sign of a cancellation error?

The first joint local model changed 36,848 logits and 20 top-32 sets on the 1,048,576-step forward replay. The maximum absolute feature change was only $1.20\,10^{-7}$. Inspection of its exported splits shows that a threshold on the last gap feature is $5.5185890579512176\,10^{-17}$. For the first training title alone, 1,210 of 11,368 final gap values were negative despite an exact proof of nonnegativity. This suggests a representational error caused by subtracting nearly equal floating-point numbers. The effect on an individual's answers can be masked by a nearly unchanged global score.

## 1. Science

The gap $G=J-P$ in the [two-clue model](CLUES.md) is the integrated probability that a component contains evidence for both clues above a threshold, yet no atom contains both. Develop two positive evaluations. First enumerate possible whole components and their survival probabilities with a quadratic scan. Second sweep the thresholds from large to small, updating a binary tree of interval summaries with nonnegative terms only. Prove the time, storage and correctness claims, including repeated scores, equal thresholds, singleton documents and deterministic cuts. Compare both with enumeration and the original inclusion-exclusion estimate. Include long alternation, ties, perfectly nested signals and a test at a million atoms where feasible.

## 2. Architecture

Keep the already selected 1,024-wide static joint family and the 512-proposal cutoff. Preserve other observations, splits and scores. On the original tree isolate the effect of replacing only the three gap signals before passing them to its decisions. Check exact survival, both Euler rules at 2, 16, 256, 4,096 and 1,048,576 steps per atom (exact powers), plus an extremely fine numerical control. Compare a fast patch that sets near-zero projected gaps below $10^{-10}$ to zero. Do not equate clipping with an exact mathematical solver. Repeat the original supervised fit on the same passages with the corrected gap and compare changes with the original. As a sensitivity check, remove only the gap features, retaining the segment values.

## 3. Engineering

The primary result is the number of ordered lists, membership sets and tree outputs changed by refinement relative to the **same model at exact survival**. Separately count changes relative to the former trained decisions and compare the actual source recall. Time the competing kernels and count any fresh computation. Use a short positive scan for small documents and reserve the tree for long examples. Check that the calculation of the number of segments is numerically stable too. Do not count changes to the decision function as faster execution of the original implementation. This investigation follows inspection of final results and remains exploratory.
