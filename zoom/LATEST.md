# What changed after the first timed book experiments?

**17 December 2026** · [Acceptance tests](GOALS-UPDATE.md) · [Research gaps](GAPS.md) · [Detailed record](STATUS.md) · [Short report](output/pdf/Vectorai-Checkpoint.pdf)

The late experiments answer a practical question. If a reader has already located two plausible passages, can it predict which words deserve the most processing? **Yes, with a measurable loss in answer quality.** The fastest measured schedule spent 4.16 seconds processing 1,024 questions that took the full reader 6.95 seconds. Each question came with the marked passage and a rival. Choosing the two passages from the collection remains a separate job.

## The three scoreboards

| Goal | Best relevant observation | Decision |
|---|---|---|
| 1. Semantic zoom | On [60 books](evidence/GUTEN.md), complete supporting phrases grew from 675 to 957 to 1,126 of 1,800 as exact views grew from 48 to 112 to 224 words. [Allowing several runs](evidence/BIND.md) brought an earlier direct method to 2,860 hits across 5,400 views. | Still open. Require gains at **every** width over strong direct choices, reliable meaning and negation protection. |
| 2. Drastically cheaper repeated inference | [Three runs of 10,000 fresh questions](evidence/QUEUE-LIVE.md) took 166.98 seconds in total against 166.80 for the cheapest qualifying alternative. [The later 1.67× result](evidence/HEMLOCK.md) measures the reader with supplied candidates. | Still open. At comparable quality, total time would have to be at most 83.40 seconds for that earlier three-run comparison. |
| 3. Adaptive computation | [Adaptive reading on prepared books](evidence/CEDAR-LIVE.md) took 16.54 seconds against 20.29 with three fixed reads. [Adaptive word selection](evidence/PEAR.md) used 65.37% of the earlier queue's neural work but missed the F1 floor. | Still open. Require a positive equal-work comparison, at least twofold fewer expensive reads at the floor, hard-case checks and real service timing. |

## New results through 22:53 UTC

**The controlled negation failure has a precise repair and a strict boundary.** After moving the word *not* between two actors, the original reader returned the same answer to the yes/no question every time. [Ask complementary questions](evidence/HYACINTH.md) and all 216 pairs become correct. Subtracting the two direct yes/no scores works equally well. Both repairs require a particular two-person contrast. The grammar matched zero of 7,240 [CondaQA test questions and passages](results/lilac_inputs.csv).

**The improved book reader still falls short.** [Integrated question likelihood](evidence/MAGNOLIA.md) recovered 696, 1,047 and 1,234 complete supporting phrases versus the strongest of 80 nested cue-protected direct choices at 702, 1,054 and 1,224. For the long view the ten-hit advantage is uncertain. [Scoring earlier answers](evidence/LILY.md) also helped over always taking the newest answer, but a simpler mixture performed better. Six exact coordinates per word occurrence sufficed to choose a best-scoring reply on both finite panels when given the true occurrence information. Predicting those coordinates from the evidence remained the obstacle.

**Fewer verification calls did not mean less computation.** [Replanning](evidence/VIOLET.md) took 6,177 perfect single-interval questions compared with 6,922 for a direct choice among seven orders. The extra planning took 15.06 seconds. Even the hindsight lower bound for arbitrary single-interval checks is 3,616, above half of the new direct count. This is separate from measuring actual model inference.

## How much resolution is needed to tell who won?

Even a two-word grid with perfect containment answers [leaves room for the ranking to reverse](evidence/ANEMONE.md) on the older book comparison. Only 155 of 1,800 questions remain ambiguous. [Targeting the exact comparisons](evidence/ASTER.md) needs 18,488 ideal checks up front or 7,591 when asking about long passages first and stopping early. Given the actual answers after the fact, even perfect ordering of these checks needs 4,991. These are measurements of a comparison, with no speed claim for the reader.

## Findings after the 20:11 UTC checkpoint

**The new protected book reader is better than its predecessor but loses to the strongest direct choices.** On [1,800 questions at each width](evidence/AZALEA.md), complete protected quotations rose from 671, 995 and 1,172 to **700, 1,024 and 1,211**. The best direct choices recovered 702, 1,045 and 1,224. The matched reader without the extra derivatives was only two hits behind across all 5,400 views. [Diagnosing the short misses](evidence/CAMELLIA.md), 376 of 485 affordable failures showed none of the required positions. Only 14 complete reference answers occur literally anywhere in the corresponding books. This makes an independent answer test essential.

**The display limit is now known exactly on the novel panel.** [Counting whole marked paragraphs](evidence/DAHLIA.md), even perfect selection can finish **0, 0 and 16 of 509** four-source questions at the three requested widths. At 4,096 words the upper bound is 495. For all 1,953 requests we found a nested sequence reaching every independent coverage maximum. This justifies looking for shorter, self-contained quotations while keeping the original completion test.

**Scoring changes how book retrieval looks.** [The same 3,000 returned contexts](evidence/WISTERIA.md) at 4,096 tokens contain 2,381 complete literal phrases. A reference-only punctuation transformation gives 1,671 successes under the comparison pipeline. We keep the original score and the independent literal result side by side.

**We can bound numerical resolution for one field.** With at least 0.01% of each head's attention outside a fixed selection, [17 optimally placed samples](evidence/JASMINE.md) are necessary and sufficient in the stated observation model to answer every later visibility request within a millionth of the response scale. This result applies to a particular fixed-derivative response. It gives no guarantee for a new question, a changed set of words or the final model answer.

## What the 20:11 UTC checkpoint added

The [earlier checkpoint](https://github.com/arjmandi/vectorai/commit/de02c3f297cd2e55754f6075a0ba8fd4d56f4cd7) included CEDAR, ELM and the first prepared-book timings. The [next commit](https://github.com/arjmandi/vectorai/commit/0e706095554aa4a118e8ba6d80dd3ee8dbdda3ef) added the 25 studies below. Read the rows in order within a question. The figures use different inputs and denominators, so their speedups cannot be multiplied.

### Which words deserve more computation?

| Experiment | Observation | Consequence |
|---|---|---|
| [ROWAN](evidence/ROWAN.md) | The smaller-precision teacher preserved 74,415 of 74,546 spans on 37,273 questions. | Record the 131 differences before crediting a prediction model. |
| [MAPLE](evidence/MAPLE.md) | At half length the learned influence signal kept 1,544 of 2,048 original choices versus 1,482 with attention. Gain +3.03 points [1.44, 4.76]. | It can predict useful context. Agreement with the teacher alone cannot establish correctness. |
| [OAK](evidence/OAK.md) and [YEW](evidence/YEW.md) | Planning covered 16,777,217 integer budgets in 1.097 seconds on simulated inputs. A quarter of passage work became 42.2% of padded positions in real batches. | Charge all question and padding positions, plus prediction. |
| [PINE](evidence/PINE.md) | At quarter passage work on 1,024 supplied pairs, human-reference F1 was 85.52 against 81.82 for attention. Gain +3.70 [2.44, 5.09]. Removing diffusion cost 0.38 [−0.48, 1.28]. | Use the influence forecast. The incremental value of solving the heat equation is uncertain. |
| [PEAR](evidence/PEAR.md) | On a 2,048-question queue the shortened reader gave 83.90 F1 against 85.51 in the previous queue and 86.15 with all eight. | Better location alone was insufficient. The answer words still mattered. |
| [ASH](evidence/ASH.md) | Reconstructing absent scores helped one probability metric. Human F1 moved +0.011 [−0.081, 0.098]. | Check actual answers when refining the numerical solution. |
| [CHESTNUT](evidence/CHESTNUT.md) and [ASPEN](evidence/ASPEN.md) | A bound for one attention query improved in simulation. On actual passages a 5.60 GB cache raised 79.71 to 81.95 F1, below the adapted reader's 85.52. | The local guarantee did not justify the storage. |
| [POPLAR](evidence/POPLAR.md) | Let each departing word send its current key and value once. F1 rose from 85.52 to 86.91, +1.39 [0.51, 2.32] for 3.73% additional dense arithmetic. | The clearest improvement to the shortened reader. At the wider setting F1 reached 88.44. |
| [LAUREL](evidence/LAUREL.md) | Training on whole phrases reached 86.56 F1, compared with 86.44 for equally long training and 86.91 before further training. | Neither primary comparison passed. Keep the prior reader. |

### Which savings survived implementation?

| Experiment | Observation | Consequence |
|---|---|---|
| [FIR](evidence/FIR.md) and [CYPRESS](evidence/CYPRESS.md) | On 2,053 other questions preparation fell from 3.33 to 2.01 seconds with all 14,215,658 values preserved. | Both readers can use this schedule. |
| [SEQUOIA](evidence/SEQUOIA.md) | Regrouping and using real rows for dense calculations brought arithmetic from 61.72% to 48.62% in the respective accounting. | Test movement and padding on the actual device. |
| [TEAK](evidence/TEAK.md) | The best rectangular grouping costs between 49.9720% and 49.9845% of padded full arithmetic, or about 51.77% against unpadded reading. | Batching alone gives little room for overhead. |
| [HEMLOCK](evidence/HEMLOCK.md) | Regrouping at each cut was fastest at **1.67×**. Check F1 was 88.42 and source accuracy 96.39%, versus 89.20 and 96.00% for original full reading and 89.85 and 97.17% for adapted full reading. | Missed 2× and was 1.43 F1 points below the adapted reader. Reordering changed one delivered answer. |

### What can an equation actually preserve?

| Experiment | Finding |
|---|---|
| [HICKORY](evidence/HICKORY.md), [JUNIPER](evidence/JUNIPER.md) and [REDWOOD](evidence/REDWOOD.md) | Training complete nested paths failed to beat the best controls on paper summaries. At 2,048 levels a corrected centered update reached 1.00717 against 1.01113 for the exponential update, with optimum 1. The original advantage disappeared. |
| [WALNUT](evidence/WALNUT.md) and [ACORN](evidence/ACORN.md) | Counts stratified by length preserve every expected word F1 request. Swapping the colors of two fruits shows why they lose binding. On 2,020 actual passages the reduction from distinct word bags to independent coordinates was only 1.20×. |
| [OLIVE](evidence/OLIVE.md) and [LIME](evidence/LIME.md) | The sufficient probability for one particular answer fell from 79.19% to 50.82% with the right length information. A phrase of zero probability can still be the best answer for expected overlap. |
| [PLUM](evidence/PLUM.md) and [BEECH](evidence/BEECH.md) | The exact decoder preserved every quotation. Preparation fell from 41.81 to 0.512 seconds and decisions from 700 to 151 ms. A simpler endpoint rule took only 28 ms. These are post-inference costs. |

For the scientific, architectural and engineering priorities, see [the gap analysis](GAPS.md). For decision rules, see the [original protocol](PROTOCOL.md) and the [later requirements](GOALS-UPDATE.md).
