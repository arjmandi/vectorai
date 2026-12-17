# Does the improvement survive a more stable comparison?

[Initial test](JUNIPER.md) · [Raw step implementation](src/juniper.py) · [Mathematical test](THEORY.md#880-an-extrapolation-control-with-the-same-infinitesimal-field)

At 256, 512, 1,024 and 2,048 levels the exponential step reached a lower worst leverage than both alternatives after sixteen proposals. But the [aggregate](results/juniper_summary.csv) shows **45 rejected numerical trials out of 64** for the stronger additive method on these four graphs. It also shows four for the exponential method, which was slower. These outcomes raise a concrete concern about numerical stability. The original observation stays in the record. Any practical recommendation must include this second comparison.

## What to change

First identify the failure at each proposal by replaying the original arithmetic without catching exceptions at the outer boundary. For each graph and method require agreement with the earlier accepted, invalid and rejected counts and with the earlier determinant and peak. Record categories of failure and the attempted step, rather than treating every error as evidence of a bad mathematical step.

The additive computation subtracts the rank from a conditional expectation. That difference can be tiny beside the two quantities in the subtraction. Recompute the same field by first subtracting from each edge score its expectation on its pair of levels. Apply the forward and backward calculation to these centered scores. Normalize initial mass and propagate the conditional transitions after an additive proposal. Require the corrected and proposed masses to coincide up to roundoff on every edge. Check that the signed perturbation sums to zero within tolerance at each level. Halve the step actually attempted after a rejection, including any clipping applied before a failed numerical test. Retain the same positive step cap and sufficient-increase constants as the first test. Keep the unmodified exponential control. Charge rejections, including loss of a live edge.

Check the centered calculation and the accepted steps against explicit sums on all 512 small graphs before the scale test. A collapsed graph may have no direction in which to improve. Retain it.

## A practical comparison

Replay all fourteen synthetic graphs including the four deep cases. Use both the 16-proposal allowance and 32 proposals and compare:

1. The original unit step, the stabilized extrapolation and the original exponential step.
2. The same exponential step started after exactly **two accepted or rejected proposals** of the stabilized additive method, then starting the exponential steps at the ordinary width-based value. Early additive steps cheaply redistribute mass. The later tilt may improve the hardest paths. These two steps count against the same budget.
3. For each sequence record the measured time and best *certified* ratio seen so far, as well as the final iterate, number of failed trials and timing at first passage below 1.10, 1.05 and 1.02 times the rank. Record all 32 proposals. Stop timing before any table writes. Run the four rules in a seeded permutation per graph. These are exploratory timing observations with one trial per shape.

The primary repeat of the original comparison uses the final accepted design at proposal 16 and the same threshold on all four deep graphs. A twofold reduction in the median excess of the old control is irrelevant if the stabilized control closes that gap. The time to reach 1.05 is also informative, conditional on both methods reaching it. The additional hybrid is a diagnostic only. The three-level article result in the original comparison favored the unit step on most papers. Leave that training design alone.
