# Freeze an opening rule based on answer stability

[Question](NECTARINE.md) · [Earlier passing allowance](evidence/MINT.md) · [Earlier acquisition](LYCHEE.md)

## Observable disagreement

Before reading any full candidate use only the compact models, the locator and actual unmarked sources. Compare the original product response to the two compact modes, their best expected-overlap choices and the locator. Use their own addresses on the leading source. Also compare literal words with their choices in the other seven sources, weighted by source forecasts. All offers are formed without access to any expensive response, label, difficulty flag, reference text or collection identifier. The source returned without reading remains the highest blended source. Keep all eligible addresses and the local winner after each purchase unchanged.

For two normalized multisets of words with longer size $a$ and common multiplicity $c$, define the distance $2(a-c)/(2a-c)$ with empty distance zero. It is the largest possible gap between their word F1 scores against the same unknown reference. The same calculation gives an upper bound on variation in positional F1. Also measure one minus empirical word F1, one minus positional F1, and exact word disagreement. Score empty word responses as zero utility. Verify the formula by exhaustion before using it. None of these distances bounds error against an unconstrained true answer.

## Offers

The original LYCHEE offer is the best mean of the top $k$ premium-weighted address probabilities after subtracting the compact response's credit, maximized over $k=1,\ldots,8$ and over the two source forecasts. Use the same rule with a changed **text risk** (one minus the credit fraction). The original text risk is one minus the lower of two predicted positional F1s of the leading compact response. Other choices replace that prediction by the mean, the product-model prediction, or the minimum exact-response probability. Use the former premium (2 for a late retrieved source plus 8 for a low locator, on top of 1), a flat premium or a stronger premium (2,32).

For position, word, exact and the sharp F1 bound average disagreement over the two model modes, those modes and the locator, or those three plus the two model-specific overlap winners. Include a cross-source rule using the sharp word distance on the three modes and locator measures (two model modes and the locator per source), averaged over the blended source mass conditional on a source being present. Repeated words can reduce the text term but never change the address penalty. Measure separation only in the selected compact mode of each earlier route.

Multiply the text risk by $1+\alpha D$ for $\alpha=0.5,2$ capped at one, or interpolate between risk and $D$ taking 25% or 50% from $D$. Include a control with no disagreement term. Scale the entire opening by 0.75, 1 or 1.5 in the previous units, changing no offer after that first decision. Use all four old acquisition routes and both returns. Reproduce earlier offers exactly at default values. The **primary** uses the original full reader and MINT 914, lower expected overlap, (2,8), the sharp word bound with both modes and the locator, multiplicative 0.5, and opening scale 1. The source premium and ordering are observable. The identities of the hard examples remain hidden.

## Comparisons

Use 1,535 calls per 2,048 requests, the largest integer satisfying the earlier twofold tolerant bound on both queues. The other allowances are 1,408, 1,472, 1,504, 1,664 and 1,760. At the primary allowance on the first queue, for tolerance one point and zero, independently minimize the maximum positive shortfall across the original four quality floors, breaking ties by better overall F1 then earlier index. Select overall and separately per acquisition route. Carry these decisions across queues. Never tune on the second queue. Keep the primary and all earlier default rules at each allowance. Include every single-coordinate intervention at the primary point. Under every resampled queue take the integer part of its request count times its allowance divided by 2,048, with no free round-ups. Recompute the decision order, the two types of randomization, exact expected random assignment, the fixed and mixture controls and the paired gaps. Report all four quality means and the uncertainty on the scarce hard cases.

These are follow-ups using familiar data. Matching a floor in means would still leave uncertainty, transfer, cost of computing the compact outputs and time for the service outstanding.
