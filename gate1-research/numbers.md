# Which positions should a date-oriented writer protect?

**Development plan.** The [measured first choices](counter-angles.md) suggest two different explanations for a missing year. The original state loss may choose a packet that sacrifices a number for more common words. Alternatively none of the available schedules may isolate the number, even with exact knowledge of the correct direction. The cheapest distinguishing experiment is to search the existing menu with a different loss, preserving all readers and byte accounting.

Use the [seven development pairs](counter-data.md) at 768 and 704 bytes per version. The first rate is shared with the observed failure. A [fixed active plan](counter-screen.md) already saturates the development edit score at 768 B. Remove another 64 B to put the easier cases under pressure, for exactly 512 fewer signs per record when no padding is needed. The 704 B test is exploratory. The reserved panel stays under its original protocol. Never grade an improved plan on that panel as fresh evidence.

## Keep the record unchanged

The frozen encoder produces three-block cased states. The earlier inverse gives one direction estimate per position, using the temperature-two mixture. A public flag for a direction is one if the tokenizer renders at least one decimal digit in that direction. This table is computed once from the public vocabulary. It is intentionally broad enough to include dates, dates split into pieces and unrelated numbers. It has no access to the question, annotation, other version, source, true direction or changed-site locations.

For each of the fifteen paid readers in the [original menu](counter-registered.md), fit all four measurement schedules, each with a hard or soft lift. Under the original rule minimize centered squared error plus first-choice mismatch rate. For the new rule first minimize the count of disagreements with the estimated directions at positions where the estimate or the prediction contains a digit. Use the original score and then menu order for ties. This also penalizes a spurious number. Minimize within each method independently. Allow the direct selector to use the same ordering across methods. Both objectives use the same record structure. The chosen recipe already occupies the header and the reader needs no additional flag.

For a fixed reader and candidate set, the new rule weakly reduces the **estimated** number of numeric substitutions. This follows by minimization and says nothing about the true substitutions, state error, answer selection or causal role of the field. If the estimated error falls and the annotated error stays high, check the direction estimate, candidate coverage, unrelated number substitutions and later lexical lift separately. If a method keeps its same plan, it must reproduce the old predictions.

## Checks

1. Reproduce the original 768-byte pilot packet digests before interpreting a change. Check one development pair first. Report any measured change in year sites and first choices, even if the answer outcome ties.
2. Keep the 14 writes independent. Compare the field and the best eligible direct arm, and measure the paired change in the field itself. Hold the full source group together for 10,000 resamples. Retain the seven previous outcomes and all seven groups, all 62 edits and all 59 questions. Treat comparisons as descriptive and recompute the best rival in every draw. Contrast the two scoring rules at each rate and report simultaneous limits across the 42 comparisons. Include the five earlier generic state baselines at these costs if claiming an advantage over the eligibility set.
3. Reconstruct in the isolated worker. Every read gets one record and fresh prompts. Verify status against the source in the grader only. Report the cost of the public flags, every fit including candidate selection, the full packet, the answer stage and an actual failure. Count any paid precomputation only once per deployment policy.

This is an allocation test. Any gain shared with direct readers belongs to the design of the writer.

## A deterministic check on the change of loss

Let $\pi$ keep each public direction containing a decimal digit distinct and send every other direction to the same symbol. The numeric substitution count $D(x,y)$ is just Hamming distance between $\pi(x)$ and $\pi(y)$. It is a pseudometric on sequences of directions. In particular swapping two nonnumeric directions costs zero. For true pieces $t$, writer estimates $r$, initial choices $u$ under the original loss and $v$ after the change, put $e=D(t,r)$ and $g=D(r,u)-D(r,v)$. The same feasible menu is essential. Minimization implies $g\geq0$. The triangle inequality in each direction gives
$$
g-2e\ \leq\ D(t,u)-D(t,v)\ \leq\ g+2e .
$$
Thus any estimated gain exceeding twice the writer's numeric estimation error forces a true numeric improvement at the first choices. When $e=0$ the two gains agree exactly. Errors involving only other words cannot invalidate this result.

Let $u',v'$ be the final lexical predictions. The same argument adds at most $D(u,u')+D(v,v')$ to the width on **each** side. This gives a sufficient criterion for a strict reduction after projection. Evaluate the bounds using the independent grader, without passing these quantities into fitting. A change at an unasked number can improve the count without improving any answer. Neither the location of an edit nor the annotations are assumed known, so this is not a bound on the verified questions.

## One-pair diagnostic

**At 704 bytes prioritizing numbers took the field from zero to five verified pairs out of seven. The direct prior rose from three to six.** This is one previously seen development collection, so no resampling interval would be meaningful. The original verified six with full states. The eight changed positions include four targeted positions. We verified all 160 records and replayed the previous 768-byte pilot digests.

[Every method](number-pilot-summary.csv) · [Paired records](number-pilot-pairs.csv) · [Bounds](number-pilot-bounds.csv) · [Verification](number-pilot-audit.json) · [Stage costs](number-pilot-costs.csv) · [Written packets](number-dev-writes/) · [Read responses](number-dev/)

| Bytes and writer | Field error | Best direct error | Verified field / 7 | Best direct / 7 | Field edited sites correct in both / 8 |
|---|---:|---:|---:|---:|---:|
| 704, original | 41.826% | 41.758% stack | 0 | 3 prior | 3 |
| 704, protect digits | 45.940% | 43.013% single | 5 | 6 prior | 7 |
| 768, original | 12.527% | 9.655% single | 6 | 6 prior | 8 |
| 768, protect digits | 12.527% | 10.605% selector | 6 | 6 prior | 8 |

At 704 B the low-rate change eliminated eight field digit errors, three in the original and five in the edited record. There were zero numeric errors in its inverse estimate and no numeric changes in the final projection for either selected field fit. The inequality therefore predicts exactly these gains. The price was **29 fewer correct pieces** overall, from 918 to 889 of 1,044. The prior also traded seven correct pieces overall for one fewer digit error. No compressed method got an exact 48-word paired window at this rate.

At position 4 the year changes from **1966 to 1975**. The first field policy decoded 1972 and 1976. Protecting digits changed those guesses to **1994 and 1978**, still wrong. Both answers selected [4, 5). The revised direct prior preserved the required years at this position and verified both. See the [original](number-dev/00-704-before.json) and [edit](number-dev/00-704-after.json). At 768 B the field's packets remained identical under both objectives and that pair was correct.

One pair at 704 B costs 1,408 B, comprising 64 header bytes, 808 for regions and 4,288 sign bits. At 768 B the sign count rises to 5,312. The shared flag table marks 1,694 of 50,265 entries and occupies 50,265 bytes in memory. Creation took 0.073 seconds. At 704 B the digit fits and reads summed to 5.61 and 4.14 seconds for the field, 4.02 and 4.04 for the prior. Fits for the selector with shared preparation took 23.77 seconds and its reads took 3.46. Peak RSS reached 1,159,036,928 bytes for writing, 1,435,172,864 for reading and 1,488,715,776 for grading. Device peaks are in the cost and audit files. Preserve the plan for all seven development pairs. Do not select the better rate after grading.

## Can another measurement schedule recover the same site?

This [diagnostic](number_options.py) uses the source only after all digit and original fits have been graded. The four schedules per reader use active or broad priors, each with threshold shift 384 or zero. Switching the final lift from hard to soft cannot change the argmax immediately before that lift. It can change the final words. The diagnostic applies only at that first decision. All selected packet hashes and first-choice totals must replay. No diagnostic choice is saved as a new deployed method.

For a fixed reader and collection, let $a_{jk}$ indicate correctness of choice $j$ at edited site $k$ in the first version and $b_{lk}$ that of choice $l$ in the second. There are four choices per side. For the direct union let each side also choose the program independently, giving 56 choices per side. The same schedule applies at every position of the record. The largest count that any selection from that menu can attain is

$$
B=\max_{j,l}\sum_k a_{jk}b_{lk}.
$$

With $R=\sum_k\max_{j,l}a_{jk}b_{lk}$, a selected count $S$ out of $n$ has the decomposition

$$
n-S=(n-R)+(R-B)+(B-S).
$$

All three terms are nonnegative. They count sites impossible under the menu, extra sites lost because one schedule pair must serve every site, and the remaining gap to the best joint choice. The last choice knows both versions and the correct labels. Its gap need not be achievable by a legal independent writer. Compute this separately on all changed sites and on the subset tied to questions. Generic state codecs have no comparable first discrete direction and stay in the actual endpoint competition. [Tests](test_number_options.py) include a case with all three losses.

### Pilot result with all four schedules

[Every changed first choice](number-pilot-options.json) · [Menu limits](number-pilot-limits.csv)

The remaining missed year is available under another paid plan. With the active frequency prior and zero shift, five signs before and seven after leave **one** compatible direction at position 4 in each version. All 15 lexical readers then recover **1966 → 1975**. The protected field instead chose the shifted active plan, with three and two compatible directions, and missed both versions.

There is a direct conflict in the first version. Position 4 gives 1966 under the field **only** on the active unshifted plan. At position 433 the field gives 2015 **only** on the shifted active plan. The same conflict occurs for the prior. One global schedule cannot do both. The field has another conflict after editing. Position 4 then needs one of the two unshifted plans, while position 457 needs the shifted active plan.

At 704 bytes all eight sites are reachable one by one. The field can get at most seven together and at most three of four targets. The protected field attained both limits. Even a label-informed choice over all 56 direct possibilities per side gets at most seven total sites, but the prior can get all four targets. At 768 bytes all eight sites and four targets can be correct together for both. Regeneration took 26.37 seconds with peak RSS 872,071,168 bytes. These are first decisions on one development source. They say nothing conclusive about the later contextual reconstruction or the other six pairs.

A better selector over these four global schedules cannot close that last gap at 704 B. A local change of shift could. It must either be predictable from the decoded prefix or have its location and value charged to the record. Any reduction in sign capacity also has to be counted.

## All seven development pairs

**At 704 bytes prioritizing digits changed 39 of 62 correct edited positions to 60 of 62 for the field. Verified answer pairs increased from 13 to 25 of 59. The best direct method verified 27.** The application-specific objective helped while a differential-equation advantage remained absent. These are exploratory results on previously seen data, including the pilot.

[1,120 verified packets](number-audit.json) · [Reader outcomes](number-dev/) · [Fitted menus](number-dev-writes/) · [All scores](number-summary.csv) · [Paired uncertainty](number-comparisons.csv) · [Per source](number-pairs.csv) · [Costs](number-costs.csv) · [Limits](number-limits.csv) · [Choices](number-options.json)

The reader receives a separate 704- or 768-byte record per version. The writer inspects the embedding, with no supplied year indices. It can select either offset and either profile plus the lift for each legal method. The selector chooses across all direct methods using the same objective. The four versions of the comparison below are fixed choices of objective and cap. The best direct is identified separately for each outcome. The full-state teacher verified 30/59, recovered all 62 edits and reproduced 7,288/7,288 pieces.

| Bytes | Fit objective | Field error | Best direct error | Edited positions, field / best direct | Answer pairs, field / best direct | Field minus best, paired 95% in points |
|---|---|---:|---:|---:|---:|---:|
| 704 | State | 35.972% | 35.783% | 39 / 58 | 13 / 24 | −18.64 [−34.38, −6.67] |
| 704 | Digits first | 38.269% | 37.947% | 60 / 60 | 25 / 27 | −3.39 [−8.48, −1.33] |
| 768 | State | 9.485% | 8.483% | 61 / 61 | 30 / 30 | 0 [0, 0] |
| 768 | Digits first | 9.545% | 8.818% | 62 / 62 | 30 / 30 | 0 [0, 0] |

The ordered comparison uses 10,000 paired draws of seven collections, seed 191784, with the direct maximum or error minimum recomputed in each draw. Among 42 descriptive contrasts, the adjusted 95% limits for field minus best direct answers at 704 B were [−44.29, −3.57] and [−12.77, 0] points. The state selector had the smallest direct error in all four cases. The frequency prior verified both answers on every pair the digits-first field verified. Five full-state successes were lost by the digits-first field. The first is question zero on the pilot collection, where the 1966 → 1975 change went missing.

Within the field, at 704 B the gain in edited-position recovery was +33.87 points, paired [16.18, 51.61] and simultaneous [7.31, 59.39]. The gain on verified answer pairs was +20.34 points [3.70, 38.89], simultaneous [0, 51.67]. Centered error increased by 2.30 points, paired [0.94, 3.67], simultaneous [0.26, 4.40]. Correctly spelled pieces fell from 6,631 to 6,521 of 7,288, and no 48-word paired view succeeded for either objective with the field. At 768 B changing objective added one edited position and zero answers. It reduced paired 112-word successes from 23 to 22. The 48- and 224-word counts held at 28 and 20.

The four-schedule menu has a sharp development limit. Every changed site is individually reachable at 704 B. Simultaneously, the field reaches at most 60 of 62 and 31 of 32 question-linked sites before the final projection. Even a label-informed choice over all available direct lexical readers and global plans can reach at most 60 of 62, though it can preserve all 32 linked sites. The field's digits-first fit achieved 60 and 31. At 768 B the entire set can be recovered. The [regional study](zones.md) changes the restriction on schedules.

The fourteen field packets at 704 B used 448 header bytes, 5,612 region bytes and 30,368 sign bits. At 768 B they used 37,536 sign bits, with the other counts unchanged. The prior had identical charges. There was no padding. Digit flags are 50,265 public bytes with 1,694 positives. The writer spent 0.044 s on the flags and 1.56 s on shared encoding. At 704 B for digits first, the field spent 27.59 s writing and 17.84 reading, the prior 22.66 and 17.04, and the selector 129.44 and 17.21. Peak writer, grader and reader RSS reached 1,414,938,624, 2,145,058,816 and 2,157,314,048 bytes. These mixed pilot and second-device timings are descriptive. All stored results matched the device-side SHA-256 manifest.
