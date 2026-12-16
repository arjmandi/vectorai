# Can we price the risk of losing a good answer?

[Original upper calculation](CEILING-PROOF.md) · [Measured numerical and model gaps](evidence/CEILING.md) · [Earlier hidden-source model](THEORY.md#148-predicting-what-an-answer-will-be-worth-before-reading-it)

## The obstacle

The last upper calculation permanently retained the original value of the best cheap answer. A real observation can discredit that answer. Refining a numerical integral to arbitrary precision cannot undo the advantage given to that comparison. Here we retain the same one-source model, keep old proposals and make the value of the leading proposal change when the reader inspects it. We seek a criterion equivalent to the strongest zero-gain certificate in a stated comparison class.

In [local hedging](https://arxiv.org/abs/2410.19011), Scully and Doval relate nonobligatory inspection to a lower bound for minimizing a price and discuss Whittle's integral bound. In [Doval's search problem](https://www.sciencedirect.com/science/article/pii/S0022053118300073), selection without inspection is possible. [Current work on multiple selection](https://arxiv.org/abs/2612.07825) studies a different decision. Here each addressed answer has a cheap estimate, and inspection can produce an improved replacement. The expected reward for using the cheap answer at an address can be strictly lower than the expected reward for using the best answer there after inspection. The prices below come from the earlier **history-dependent** observation process, with a coupled lower bound applying to all purchased subsets.

## Proposed test

Use $a_i,Y_i,b,z,c_i,\lambda,d_i,h_i$ and $f$ from the [two-variable recursion](CEILING-PROOF.md#1-which-two-numbers-survive-a-purchase). Hold the history fixed. When the best available answer comes from an uninspected site, call that site $j$. Denote its current value by $B=a_j$. Choose a scalar $t$ between the strongest remaining alternative (including $b$) and $B$. Charge
$$
x_i(t)=h_i(t)\quad(i\ne j),\qquad x_j(t)=h_j(t)+t-B .
$$
We will prove when one such scalar certifies stopping, how to recover the best bound at all current masses, and how to verify optimality using at most two affine functions and one set-maximization check. When $b$ is already best, use the original test with $t=b$ and no special site.

## Comparisons

This is a follow-up to 3,072 known artificial examples. For these examples, report how many actual optimal stops were certified before and after the change. Verify the values against exact rational optimization. Look at cap width, localization error and the number of supporting-line queries. Compare these additional upper values.

1. Reveal all the replies without paying and use the best final answer. A rational chooser can ignore the information. The original reward of an unread site is never above the expected strength obtainable there in the auxiliary measure.
2. Keep the earlier [joint charges](CEILING-PROOF.md#3-a-tighter-upper-bound-that-handles-competition) but use the new two-sided limits at each address. These prices need not be best after changing the upper rule.
3. Compute a new feasible price vector by the scalar test. If the certificate fails, find the largest fraction of that vector feasible at the current mass and compute the resulting upper value. Compare with the pathwise sum bound using the selected scalar and the original costs.
4. Include the same scalar test with independent irreducible fees alone. Check how much of the improvement comes from adjusting the fallback and which requires the joint charge.

Use only the original synthetic cases for the comparison, report all failures, and use additional synthetic cases for tests. Probe for a counterexample to the converse for the **true** adaptive problem even if the comparison class is solved. Plan deployment tests separately. This calculation can only limit the value of observations under the conditional model.
