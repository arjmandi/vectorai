# Where was the information lost?

**One writer needs more precision. Another needs a better choice of patterns.** We can tell them apart without training another model. This exploratory diagnostic reopens every global and locally extended equation in the [fresh exception study](EXCEPTION-RESULTS.md). The records, fits, decoder and scores stay unchanged.

## Measure the contribution of the nonlinear term

The [projection identity](LEVERS.md) splits reconstruction error into a part the selected patterns missed, a correction the dynamics supply beyond the patterns, and the damage to the retained part. Applied to all 288 ODE configurations (16 collections × 9 conditions × 2 layouts), the generated correction alone reduced squared error on **46 of 288**. Including error on the retained part, **zero of 288** beat the best exact linear projection in their own basis. The unrounded projection is an analytical reference. It is not a byte-matched storage competitor. Some configurations have identical records, particularly where no local correction was requested. The 288 comparisons are not independent samples.

We also refitted all 144 locally adaptive records in floating point. Each fit reproduced the original 2,048-byte record exactly after rounding. We then measured the difference between the reconstruction error before and after rounding, with all locations and modes fixed. The following percentages of added error use squared errors and sums over 16 whole collections. Relative errors are square roots of pooled error energy divided by input energy.

| Input | Relative error before rounding | Relative error on the wire | Portion of final squared error added by rounding |
|---|---:|---:|---:|
| Recurring structure | 3.68% | 10.99% | 88.77% |
| Same pattern with 10% reversed scenes | 4.82% | 11.53% | 82.50% |
| With 40% reversals | 14.83% | 18.18% | 33.43% |
| Original scenes in random order | 65.51% | 65.97% | 1.39% |
| Newly sampled independent scenes | 82.99% | 83.18% | 0.44% |

As a concrete check, on the 10% edit panel, the selected subspace missed 0.22775% of the target energy. After quantization the component generated outside it increased that loss by another 0.00510% of target energy, while errors **inside** it added 1.09711%. Their sum of 1.32996% gives the reported 11.53% root error. The same earlier ODE and linear method still got every question and its evidence correct. An embedding error can hurt the wording while leaving those particular answers intact.

## How this changes the design

1. **Regular or sparsely edited sources.** Preserve the compact positional structure. Spend surplus bits on the directions sensitive to rounding. Compare competing precisions at the same cap. Giving more weight to an arbitrary interaction can amplify the wrong structure.
2. **Rearranged sources.** Changing precision alone leaves almost all the error. Try [paid membership patterns](FACTORS.md) found from the incoming states, with the direct reader receiving the same patterns.
3. **Independent sources.** No ordering trick guarantees a low rate. Estimate the number of independent distinctions needed by the requested use and reveal the quality that is unattainable at the budget.

[Per-record accounting](results/interaction-records.csv) · [Paired summaries](results/interaction-summary.csv) · [Precision replay](results/interaction-precision.csv) · [Calculation](interaction_gap.py) · [Verification](interaction_precision.py)

The summary normalizes energy differences by the energy the exact projection missed. This can make a percentage larger than 100 when very little was missing initially. The slope column estimates the derivative in [the guide](LEVERS.md) by eight-point Gauss–Legendre quadrature. It is a local diagnostic. A positive slope need not persist at full strength or after quantization. No result here compares alternative time integrators.
