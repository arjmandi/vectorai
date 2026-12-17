# Can we tell which reader wins after discarding the exact quotation endpoints?

**Even perfect answers on a two-word grid do not decide this comparison.** Across three levels of 1,800 book questions the protected reader actually lost by 36 complete quotations. Forgetting the endpoints inside each two-word cell leaves a range from **127 losses to 49 gains** in net count. The critical uncertainty is concentrated in 155 of the questions. Testing exactly the parts that can change the decision is a better direction for measurement.

[Study plan](../ANEMONE.md) · [Repeated occurrences](../ANEMONE-REPEATS.md) · [Proofs](../THEORY.md#924-what-is-observed-by-interval-questions) · [Per-book results](../results/anemone_books.csv) · [Bounds and intervals](../results/anemone_summary.csv) · [A targeted alternative](ASTER.md)

## A fixed comparison

Replay [the committed reader](AZALEA.md) against the highest observed direct hit count at each width in the earlier menu of 409. The three direct choices are `direct_exact_100_50__backward` at 48 words, `direct_near_100_0__independent` at 112 and `direct_exact_100_0__independent` at 224. They need not make a single legal path. They are **fixed here** before erasing information. Their original selection already used these books. The main earlier comparison reruns selection in each resample. That is the appropriate comparison for retrieval performance.

We checked on the actual source words that the two systems recovered 700 versus 702, 1,024 versus 1,045 and 1,211 versus 1,224. A complete occurrence in a physically contiguous quotation is required. Each question remains present, including all 299 with no exact occurrence and all three with multiple occurrences. Resampling 60 whole books together 10,000 times at fixed policies, the observed average difference of −0.667 points has a 95% interval of [−1.130, −0.204]. This is a retrospective measurement study throughout.

## What survives forgetting?

Each ideal observation asks whether an interval contains a complete occurrence. In a full grid every contiguous union of cells in one source passage is observed. In the last row we use only the overlapping intervals actually requested in [GARDENIA](../GARDENIA-READ.md). We reveal the **correct bits** on those addresses, without consulting the predictor or its outputs. Grids were simulated by their equivalent endpoint constraints. No one actually submitted billions of probes.

| Maximum words per cell | Equivalent interval questions | Exact differences out of 1,800 | Separate bounds in hits | Joint bounds in hits | Joint range in points |
|---|---:|---:|---:|---:|---:|
| 1 | 50,689,661,760 | 1,800 | −36 to −36 | −36 to −36 | −0.67 to −0.67 |
| 2 | 12,732,065,730 | 1,645 | −472 to 401 | −127 to 49 | −2.35 to 0.91 |
| 4 | 3,212,794,950 | 1,569 | −661 to 596 | −170 to 91 | −3.15 to 1.69 |
| 8 | 818,280,090 | 1,495 | −839 to 755 | −224 to 130 | −4.15 to 2.41 |
| 16 | 212,180,730 | 1,389 | −1,127 to 1,037 | −297 to 196 | −5.50 to 3.63 |
| 32 | 56,957,610 | 1,239 | −1,651 to 1,549 | −432 to 308 | −8.00 to 5.70 |
| 64 | 16,320,750 | 1,048 | −2,320 to 2,250 | −594 to 481 | −11.00 to 8.91 |
| Whole passage | 731,880 | 600 | −3,890 to 3,883 | −1,372 to 1,293 | −25.41 to 23.94 |
| Paid addresses | 448,940 | 1,008 | −1,815 to 1,806 | −832 to 794 | −15.41 to 14.70 |

Each interval is sharp under an unrestricted set of occurrences consistent with those answers. The number of copies, common wording and true length are unavailable. The table counts a request as exact when its **summed** three differences have one possible value. Separate bounds allow a different hidden set for each reader. Joint bounds require the same set of occurrences for all six screens. For example, an uncertain screen copied by both readers has a known difference of zero. The point ranges divide by 5,400. They are identification ranges on the observed sample, separate from sampling uncertainty.

At two words, the 48, 112 and 224 word contrasts individually become exact on 1,765, 1,711 and 1,736 requests. The respective net hit ranges are [−24, 11], [−71, 18] and [−40, 25]. The outer paired percentile limits on the three-level average are [−2.93, 1.48] points, widening to [−3.08, 1.65] after allowing for all four reported contrasts. The four-way correction does not cover the separate grid or method choices.

**What if we know when there is a unique answer?** If the three repeated requests alone are flagged, use the sharper one-occurrence rule everywhere else. Then 1,672 contrasts are exact on the two-word grid, with an aggregate range of −107 to 37 hits. On paid addresses the number rises from 1,008 to 1,284 and the interval narrows to −561 to 547. Among the 1,501 requests with a literal occurrence anywhere, 219 have none contained in a paid address. The [cost table](../results/anemone_cost.csv) includes those requests.

## Checks and limits

On [4,096 random problems](../results/anemone_exact.csv), the two one-occurrence solvers, their attaining witnesses and the joint display masks matched exhaustive enumeration of all 156,805 states in 36,171 answer classes. They narrowed 7,121 independent ranges and resolved 824 previously ambiguous ones. Separate tests enumerated every subset of possible occurrences on one four-word passage and on two passages of three and two words.

On [synthetic addresses](../results/anemone_scale.csv), a trillion-position range with 10,000 exclusion probes and 100,000 signed intervals took 0.691 seconds for a planted case and 1.093 seconds for a random case, after 0.005 and 0.004 seconds of preparation. Additional traced Python allocation during the sweep peaked at 10.16 and 8.75 MB. Input generation, the input lists and resident process memory are additional. Runs shared the machine with other studies. The largest coordinate range was $10^{15}$ positions with 10,000 terms. The sweep solves one weighted comparison. It does not evaluate a trillion model states. The unknown-count version enumerates possible masks of six screens and scales differently.

**Consequence.** Uniform numerical precision does not determine the depth of a summary. For two readers deciding between particular excerpts, focus additional measurements on questions whose signed contrasts remain uncertain. The [next test](ASTER.md) measures the value of that distinction.
