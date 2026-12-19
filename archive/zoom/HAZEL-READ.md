# Freeze the quotation measurements

[Question](HAZEL.md) · [Pilot](HAZEL-PILOT.md) · [Pilot comparisons](results/hazel_pilot_compared.csv) · [Branch isolation](results/hazel_pilot_siblings.csv)

On the first four fitting examples selected for diagnosis there were 3,274 possible starts and 4,126 legal next-token scores. Changing a sibling left all 3,917 unrelated scores exactly unchanged. Preferred legal tokens matched on 46 ordinary checks and four entire-input checks. The largest discrepancy in log probability was **0.875** and in conditional log probability **0.875** under different execution shapes. The 418 full-input endpoint comparisons agreed exactly. Two of 1,021 attempted word cuts were unrepresentable. This is a reason to fix execution geometry and check the stability of decisions. Four questions provide very little evidence of meaning.

## Measurements without labels

Use the previously sealed prompts in the exact book order for 24 fitting, 16 development and 60 evaluation books. One isolated prefill per question. Save a floating-point log probability over the entire vocabulary at each legal edge, computed in the same branch layout as the pilot. At most six opening tokens, with singleton starts absorbing. Use both raw probability and the within-branch conditional law. For the latter, take the four highest-probability starts at the last resolution after dividing tied mass equally. Use stable order. Copy at most 112 whole words at each of those sites, recording both conditional log probabilities at each representable cut. At a piece end the next token is the terminator itself. There is only one possible token there. Never count that boundary as an observed preference to stop.

Save all word and score offsets with their input digests. Retain the full fitting, validation and evaluation measurements locally. Release aggregate counts, timing and fingerprints only. Exclude no question on confidence, ambiguity, consistency or whether an answer is available. The copies are constrained measurements. They do not prove that the unconstrained model would produce those tokens. Use no other prompt's prefix, label or cached decision.

## Independent checks

In a fresh process, reload and validate every measured array, regenerate every assigned branch and endpoint identity from the literal source and prompt, and repeat one entire reading per book chosen deterministically by the input digest. Require exact agreement at fixed shape, including copies. On the repeated request compare the root and a most probable non-root split with ordinary independent causal evaluation. Change a sibling and check unrelated scores again. Inspect conditional preference disagreement rather than using a general numerical tolerance to erase flips. Recheck a full independent deep copy on each tenth book starting with the first in each split. The short and large layouts may differ numerically. Report the resulting uncertainty.

Do not pick an endpoint law, final display or summary on the evaluation measurements. Develop these from the fitting books and select using the development books. Fix any new decision rule, the conventional readers with the same measurements, and the previous strong readers before comparing display outcomes. A time for producing these diagnostics excludes the rest of the service.
