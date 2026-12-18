# Can the same passages support every part of a human answer?

**An answer restricted to one span cannot match the best direct screen count at 224 words on these pages.** Even allowing a single span as long as a reader crop and using the answer key, the limit was 2,809 complete answers. The leading direct screens displayed 2,848. Allowing six short spans lifts the limit to 2,935. That leaves room for just 86 missed opportunities to keep a one-hit lead. This calculation measures what the representation could support. The reader still has to find the answer.

[Plan and related work](../MULBERRY.md) · [Proof and counterexamples](../THEORY.md#1000-an-exact-field-of-answer-sets-in-overlapping-source-windows) · [Earlier six-reader lists](GINKGO.md) · [Replication](../REPRODUCE.md#od-count-exact-answer-sets)

## What changes in the representation?

We use the same unmarked Natural Questions page, the same question and the same retrieved inputs. A candidate answer can now contain up to six disjoint half-open intervals of original text. Two touching components keep separate addresses. All must appear together inside some input crop. Repeated observations of exactly the same set count once. We do not assemble parts from different annotations. Every required boundary must map back to the original token. Both boundary words must be visible to the reader. A short component costs at most 30 subwords. The longer setting removes this cap within the reader's 256-subword input.

We checked all **7,830** evaluation requests on **6,930** normalized titles. Of these, 3,340 have a literal answer accepted by the earlier grading rule. Some other answers are yes or no, or lack enough positive annotations. Every request stays in the denominator. The grader finds the minimum legal display of a complete alternative with the wider cue guard and up to three excerpts. That display can be kept as the allowance increases. The guard enforces sentence boundaries around a fixed set of cues. It does not certify meaning.

| Possible, with references unless specified | 48 words | 112 words | 224 words | Before display limits |
|---|---:|---:|---:|---:|
| Strongest direct screens, actual visibility | 2,453 | 2,669 | 2,848 | — |
| Strongest direct screens, nested with wider guard | 2,334 | 2,529 | 2,771 | — |
| Any proposal named by the six earlier readers | 2,399 | 2,512 | 2,638 | — |
| One short component | 2,538 | 2,655 | 2,779 | 2,896 |
| One component up to the input length | 2,563 | 2,685 | 2,809 | 2,928 |
| Up to two short components | 2,613 | 2,734 | 2,863 | 2,983 |
| Up to three short components | 2,634 | 2,757 | 2,885 | 3,006 |
| **Up to six short components** | **2,675** | **2,802** | **2,935** | **3,058** |
| Up to six components up to the input length | 2,690 | 2,821 | 2,953 | 3,077 |
| Complete text inside any of the same crops | 2,705 | 2,839 | 2,973 | — |
| Anywhere on the page, wider guard | 2,914 | 3,058 | 3,191 | — |

At 224 words, one short component misses the direct count by 69. Relaxing the length cap recovers only 30 of those. Allowing multiple short components recovers 156. On the 198 questions where **every** accepted literal answer has multiple components, the prior lists allowed 30, 32 and 33. The new representation supports 112, 125 and 136, and 144 before display limits. Adding components also helps when the single-span alternative for the same question lies outside the available inputs.

[All counts](../results/mulberry_eval_summary.csv) · [Selection pages](../results/mulberry_val_summary.csv) · [Original crop and page ceilings](../results/ginkgo_eval_summary.csv)

## How hard is it to turn capacity into a lead?

| At the six-part, 30-piece ceiling | 48 | 112 | 224 |
|---|---:|---:|---:|
| Actual direct hits impossible under these constraints | 138 | 114 | 93 |
| Other pages with a possible gain | 360 | 247 | 180 |
| Possible lead over the leading direct screen | 222 | 133 | 87 |
| Minimum share of opportunities needed for any lead | 91.74% | 95.29% | 97.07% |
| Maximum lead in points | 2.84 | 1.70 | 1.11 |
| Simultaneous 95% limits for that difference | [2.09, 3.45] | [1.06, 2.24] | [0.59, 1.57] |

The stronger direct visibility comparison allows different methods at each width, including independent layouts and a narrower cue set. It gives the direct reader a hit for showing the correct words even if it cannot identify them. The comparison above requires the proposed system to be capable of both naming and displaying a supported answer. A system optimizing visibility alone could include the right words incidentally and exceed this ceiling. Conversely a system that guesses the wrong set cannot claim the full number. Real gains require evaluating the chosen sets and displays with no key.

The additional opportunities over the previous six-reader lists were 276, 290 and 297, with zero losses at all three widths. Even the enlarged inventory leaves 30, 37 and 38 cases possible within a crop but unavailable to these exact short pointers. On the 3,653 requests outside the earlier short-answer panel there were only 87 literal positives. At 224 the new bound was 28 on that subset, versus 29 direct hits. The all-page result depends on the earlier panel.

We used 10,000 paired normalized-title draws. The grader reselects from 1,306 direct methods and 856 matched direct alternatives inside every draw. Simultaneous limits use a three-width adjustment. These are exploratory intervals for the difference between a limit and a realized comparison. The point difference of −39 for one long component has a per-width interval of [−1.00, −0.06] points at 224, with adjusted upper limit +0.03. The observed impossibility is exact for these inputs. It does not imply the same shortfall in every population.

[Crossings](../results/mulberry_eval_crossings.csv) · [Paired draws](../results/mulberry_eval_paired.csv) · [Anonymous title counts](../results/mulberry_eval_titles.npz) · [Original rows for replay](../results/ginkgo_eval_titles.npz)

## What the equation bought

The program updates six coefficients as word boundaries pass, integrated exactly between events. It processes 122,222 nonempty crops, of which 99,806 add a new right endpoint after sorting. At the short cap there are 257,344,076 appearances of a legal single span and 247,028,743 distinct physical spans. Exactly six components yield **72,512,983,012,510,974,443,279** different sets summed over requests. Those are alternatives before observation. They do not measure information gained or words recovered. Counting them is feasible because the representation stores sums over shared prefixes.

Two full evaluation scans including input reconstruction and sampled checks took 18.52 and 17.92 seconds while other work was running. The selection scans took 4.38 and 3.98 seconds. These timings exclude neural inference and serving. Independent direct enumeration on 82 evaluation pages checked 2,569,120 unique singleton spans at the short cap and 7,919,188 at the long cap. Small exhaustive tests check all component counts, masking gaps, non-unit costs, repeated crops, touching intervals and counts above 64 bits. All counts and summaries were recomputed. The public title file adds only the new columns aligned with the earlier anonymous counts.

[Integer coefficients](../results/mulberry_eval_counts.csv) · [Selection counts](../results/mulberry_val_counts.csv) · [Native scan](../native/mulberry.cpp) · [Exhaustive tests](../tests/test_mulberry.py) · [Round-trip tests](../tests/test_mulberry_grade.py)
