# Can we choose better quotations by differentiating a relevance model?

**The localization model improved. The derivative added little.** Across 60 books we delivered nested, protected quotations containing 2,935 complete references in 5,400 views, up from 2,838 using the old forecast with the same protection. A matched fit **without** the new derivatives reached 2,933. The strongest comparison at each width reached 2,983 in total. The first goal remains open.

[Plan](../AZALEA.md) · [Decision fixed before grading](../AZALEA-DECISION.md) · [Paired results](../results/azalea_paired.csv) · [Individual policies](../results/azalea_scores.csv) · [Causes of missed evidence](CAMELLIA.md) · [Proof](../THEORY.md#920-a-certificate-for-three-nested-sets-of-quotations)

## What can a reader actually show?

A complete hit means all the reference characters occur together in **one** displayed piece of an original passage, ignoring case. Every displayed character is taken from its recorded location. Displays may have several pieces. At every width the chosen method includes every earlier word and the rest of each touched sentence containing an identified negative or limiting expression. Kept all 1,800 questions at each width. There were two empty short screens. A complete quote can still fail to explain an answer.

| Words | 48 | 112 | 224 | Sum |
|---|---:|---:|---:|---:|
| Maximum complete phrases without protection | 1,271 | 1,494 | 1,501 | 4,266 |
| Maximum under protection | 1,185 | 1,479 | 1,498 | 4,162 |
| Previous forecast under identical protection and solver | 671 | 995 | 1,172 | 2,838 |
| Best per width among 364 archived alternatives | 693 | 994 | 1,177 | 2,864 |
| Matched new fit using ordinary signals | 700 | 1,021 | 1,212 | 2,933 |
| **Chosen nested fit adding derivatives** | **700** | **1,024** | **1,211** | **2,935** |
| Best direct among 409, including independent displays | 702 | 1,045 | 1,224 | 2,971 |
| Add 32 controls with the same derivative information | 714 | 1,045 | 1,224 | 2,983 |

[Availability by book](../results/azalea_test_bounds.csv) · [Policy totals](../results/azalea_test_results.csv) · [Checks on displayed words](../results/azalea_test_grades.csv)

The best alternatives in the last row can erase text as views grow. For instance, the winning short configuration, used independently at all three scales, discarded 9,871 previously visible positions across 1,064 requests. Keep that strong comparison. A single fixed **nested** direct rule, choosing the largest view first with the matched estimates, also reached 702, 1,028 and 1,212. Thus the absence of an advantage survives a meaningful nesting restriction.

## How large is the difference?

Each entry below gives the chosen reader's percentage-point difference and a paired 95% interval. Each of 10,000 draws sampled 60 whole books with replacement, keeping their 30 requests and reselecting the strongest observed alternative separately at each width. The mean is over the three widths. Reused evaluation books make every comparison exploratory.

| Against | 48 words | 112 words | 224 words | Mean |
|---|---:|---:|---:|---:|
| Earlier protected forecast | +1.61 [0.61, 2.56] | +1.61 [0.61, 2.56] | +2.17 [1.50, 2.89] | +1.80 [1.24, 2.37] |
| Best archived policy per width | +0.39 [−0.94, 1.50] | +1.67 [0.56, 2.50] | +1.89 [1.11, 2.67] | +1.31 [0.59, 1.85] |
| Matched new fit | 0.00 [−0.78, 0.78] | +0.17 [−0.56, 0.89] | −0.06 [−0.61, 0.50] | +0.04 [−0.43, 0.52] |
| Best of 409 direct options | −0.11 [−1.11, 0.39] | −1.17 [−2.17, −0.39] | −0.72 [−1.50, −0.06] | −0.67 [−1.26, −0.31] |
| Best of 441 alternatives | −0.78 [−1.72, −0.28] | −1.17 [−2.17, −0.50] | −0.72 [−1.50, −0.11] | −0.89 [−1.52, −0.54] |

Bonferroni intervals covering all four contrasts against the 441 alternatives are [−1.94, −0.17], [−2.44, −0.33], [−1.72, 0.06] and [−1.65, −0.43]. Even the best **single** alternative by total score reached 2,972, a mean difference of −0.69 [−1.15, −0.24]. These are empirical comparisons of the specified selection rules. Resampling a maximum can favor a large family near ties.

## From the question to the display

1. Reopen the original 32 nominated regions in each book. Choose eight per question by combining the ranks of five previous observations. Apply the 32M Ettin cross-encoder with exact word addresses. In one reverse pass, measure the effect on relevance of changing the visibility of each key in every layer. All receivers contribute. Keep ordinary directional attentions, a projected hidden representation and the single-precision relevance for the direct reader. [Gates](../THEORY.md#919-attention-log-gates-as-an-intervention-field) · [Implementation](../src/azalea_device.py)
2. Use four out-of-book folds of the 24 fitting books to predict word membership. Joint signals place the top word inside a reference for 278 of 720 requests. Ordinary signals reach 276 and slopes alone 195. Fit a regional model and a conditional model over pairs of endpoints. Each region contributes 32 alternatives. The chosen measure mixes the new exact-boundary forecast equally with the previous wider forecast. [Word fit](../AZALEA-WORDS.md) · [Span fit](../AZALEA-FIT.md) · [Fitting results](../results/azalea_diagnostic.csv)
3. Close each hypothesis under the [sentence rule](../AZALEA-SCOPE.md). Optimize the probability of showing **all** its words. Each change of passage is a separate quotation. There was no additional charge for a jump. [Costs for jumps were studied separately](BIND.md).
4. Freeze all 122,400 addresses of views on 16 development books before scoring. The best worst-width result among the coupled derivative fits was 168, 267 and 315 hits against 170, 266 and 315 from direct controls. Commit the selected policy and all 469,800 final displays before opening final marks. The tests compared the returned texts with independently located reference intervals. [Selection](../results/azalea_choice.csv) · [Address checksums](../results/azalea_test_displays.csv)

## Was the equation or the search inaccurate?

[Checks](../AZALEA-CHECKS.md) exposed an empty attention row for a heavily padded receiver. A real token never reads a padded key. After fixing the receiver mask, the largest padded-versus-single score discrepancy was below 0.000001. The 48 centered differences on 24 regions disagreed with the analytic derivative by at most 0.000096. Across these targeted checks, correlations with one-sided slopes for dimming by 0.25, 1 and 4 log units fell from 0.994 to 0.898 to 0.750. These were deliberately selected interventions, half on the highest absolute slope. [Measured responses](../results/azalea_slopes.csv) · [Padding](../results/azalea_probe.csv)

Across 2,048 small cases the new solver agreed with exhaustive maximization over 2,231,840 physical-word assignments, of which 796,238 were feasible. It improved on the best of three orders in just three cases. On the chosen real forecast, 1,138 requests had a conflict between independent maxima. The solver improved the fitted reward over the best of three nested orders on 105 requests. It certified the optimum on 1,796 and left four with a nonzero bound after the cap. The average remaining gap after dividing by three was 0.00000188 on the probability scale. Observed gains over largest-first were four hits, +0.07 points [−0.15, 0.31]. Better estimates have more room to help than more search on this objective. [Small exhaustive cases](../results/azalea_exact.csv) · [Certificates](../results/azalea_certificates.csv)

## What did we spend?

The extra 24,000 CPU evaluations and reversals covered 2,428,971 words and 3,268,815 subword keys. The tokenizer produced 54,681 standalone spaces assigned to the following word, with no keys split between words. The new implementation changed three eight-way winners versus the earlier half-precision reader. Both new readers received the updated scores. Private measurement arrays occupied 2,060,899,008 bytes. The capture took 770.81 seconds across 3,000 requests during another device job. That excludes original retrieval and reading, fitting and serving. This experiment supplies **no** end-to-end speed claim. [Training](../results/azalea_train_capture.csv) · [Development](../results/azalea_val_capture.csv) · [Final](../results/azalea_test_capture.csv) · [Reproduction](../REPRODUCE.md)
