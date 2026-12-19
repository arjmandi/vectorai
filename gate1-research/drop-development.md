# Can the pooled test survive a new domain?

**Exploratory, on the 20 development passages only.** The 32-bit [ferry repair](pool.md) failed to generalize as an advantage over individual contrasts. At 13 bits per position plus the header, changing the measurement directions helped much more than the choice of reader. The best refitted pooled field recovered 5,210 of 5,451 pieces. An individual control recovered 5,254. At 16 bits, both recovered all 5,451. This is a measurement diagnostic before lifting to states and answering questions. It leaves Gate 1 open.

[Split](drop-data.md) • [Inventory](drop-split.json) • [All operating points](drop-settings.csv) • [Paired comparisons](drop-development.csv) • [Replay](REPLAY.md)

## Two separate losses

The [full-state readout](drop-ceiling.json) recovered the exact 20 strings, including capitalization and punctuation. The QA model returned 46 normalized answers, 44 with both the correct source range and exact source pieces, out of 206. All questions have at least one aligned gold span. Of 206 questions, 206, 206 and 21 have passages long enough for 48, 112 and 224 words. Requiring both the verified answer and nested literal views gave 44, 44 and 6 successes respectively. Full-state performance is a reference. A corrupted passage could occasionally fix a model error by accident.

* On passage 0, the model placed the answer “49ers” at positions [1,3) and verified the date March 1977.
* On passage 4, two questions ask which group was larger and which was smaller in a census. The expected answers are German American and English American respectively. With literal text the model chose the same “9.9%” at [192,196) for both. An [independent audit](drop_teacher.py) tokenized both documents and their questions through the official tokenizer, then exhaustively enumerated legal answer spans. It [reproduced](drop-teacher.json) all 30 model inputs and all 30 span choices. These failures survive removal of compression and the independent span check.
* The verified count is an absolute metric. On any follow-up we also need the fraction of previously verified answers that survive and the fraction broken by each record, so replacement errors cannot be hidden behind the same aggregate score.

The input, frozen public model, calibration and shared costs are described in [the cased study](surface.md). The full-state diagnostic including caching, the projection audit and the grader took 34.11 s in its per-passage loop, with 18.81 s in the QA predictions and a 1,538,113,536 B peak process size. The regions included the required direction at every site and the five-way full-state test chose it in 5,451/5,451 cases. No answer or gold label is used to measure a document.

## Where the paired reader fails

For length $n$ and rate $r$ the cap is $32+\lceil rn/8\rceil$ bytes including the header. Each method at a given rate gets the identical cap for each document. The two rate budgets total 9,506 B and 11,542 B versus 23,740 B of raw UTF-8. The 2,048 B fixed-cap diagnostic totals 40,960 B, **more than the raw text**. Positions are cased BPE positions in order. The prefix uses public regions and individual signs. Divert roughly $n/16,n/8,n/4$ or $n/2$ signs, rounded to whole bytes with a one-byte minimum. Test the same [pooled comparisons](pool_wire.py) as on the ferry, with four groups per site and the same [field and direct controls](pool_field.py). The individual treatment spends the diverted bits on individual comparisons at uncertain sites. The row rival can also spend all bits on prefix planes.

| Measurements | Rate | Row alone | Best field | Best direct | Paired field gain, pp [95%] |
|---|---:|---:|---:|---:|---:|
| Original | 13 | 4,822 | 4,839 | 4,962 | −2.26 [−3.36, −1.08] |
| Original | 16 | 5,383 | 5,435 | 5,439 | −0.07 [−0.27, 0] |
| Original | 2,048 B | 5,434 | 5,450 | 5,450 | 0 [0, 0] |
| Refit | 13 | 5,216 | 5,210 | 5,254 | −0.81 [−1.35, −0.38] |
| Refit | 16 | 5,451 | 5,451 | 5,451 | 0 [0, 0] |
| Refit | 2,048 B | 5,451 | 5,451 | 5,451 | 0 [0, 0] |

Each entry counts first-stage direction choices out of 5,451. The [summarizer](drop_summary.py) reselects the best fixed setting on **both** sides in each of 10,000 paired resamples of 16 source groups. The [simultaneous limits](drop-development.csv) adjust for six comparisons. These exploratory intervals do not account for design on development. They cannot establish generalization. [Original records](drop-pilot.json) and [refitted records](drop-refit.json) contain all counts by passage, rates, and combined loop times. A [padding bug](drop-padding.md) was fixed and rerun before the comparison. The pilot reconstructs the measurements from bytes in process. Deployment still needs fresh-process reading and separate costs.

**A restriction that can be proved.** After the prefix, both the pooled and individual comparison stages can output only the first or the second candidate at each position. The number of targets in these two slots is an upper bound on the number of correct discrete choices. This holds for the actual prefix, for any dynamics on this pair. It does not bound a subsequent jointly trained decoder or a different prefix. Before reserving any bits the original 13-bit row has only 5,188 targets in those slots. With half a bit per site diverted, the bound is 5,015. In contrast the actual individual treatment got 4,962. At 2,048 B the cap still fails to fix passage 7, position 67. The source says “November”, the top two are September and February. One of 40 measurements disagrees with the November center, and November ranks third. [Rank evidence](drop-ceiling.json).

## Repair the continuous measurements first

For the public directions $V$ of a region and the previous bank of coefficients $A$, form $G=VV^\top$. Use $(G+\lambda I)^{-1}A$ as coefficients and renormalize every column to unit root mean square response over valid centers. The actual scalar projections use the same continuous input as before. No new per-document side information is added. Invalid padded directions contribute zero. The [sweep](drop-geometry.csv) varied the ridge, soft correction, scheduler gain and likelihood slope. The refit uses ridge 1, 35% soft correction and gain 6. The read slope is 12 at rate 13 and 6 at the other two rates. All settings are in [the detailed log](drop-planes.json).

At rate 13 the ordinary row method gained 532 choices and damaged 138. On passage 0 the year at position 14 changed from the wrong 1975 to 1976. On passage 1 the name at position 40 changed from the correct Walker to Irving. At rate 16 all 68 prior misses were fixed. A score of 5,451 at both larger budgets leaves no room for strict improvement on these pieces. The next comparison needs the lower rates.

## Why starting with the two leaders was worse

Consider a noiseless binary query with alternatives ordered by posterior mass $p_1\ge p_2\ge\dots$. Under optimal single-guess decoding, the expected accuracy after the query equals the sum of the largest masses on each side. It is at most $p_1+p_2$, attained whenever the query separates the first two. For distinct unit vectors $a,b$, the sign of $\langle x,a-b\rangle$ separates the two centers exactly. Neither fact proves optimality after several bits or for a noisy measurement.

The [angular pilot](angular-pilot.json) selects comparisons from the paid prefix using integer posterior masses. The best tested policy at 13 bits obtained 4,307/5,451. Of 27,232 queries, only 11,946 included the correct alternative in the pair. All of these had the correct sign. Of the others, 1,501 signs differed from those at the true public center. With the true center substituted at the writer as an ineligible diagnostic, the result was still only 4,666/5,451. The poor result therefore persists without projection noise. The [audit](angular-diagnostic.json) also shows 9,895 splits with a predicted probability outside [0.25, 0.75]. The greedy one-step result left much of the remaining uncertainty unresolved. The angular geometry and likelihood tables add 5,152,776 B of shared working arrays.

Of 235 ordinary refit errors at rate 13, 148 occurred on directions appearing elsewhere in the passage. Only 27 of the errors had a correct occurrence to copy. Repeating the same planes can repeat the same mistake. The next experiment changes the directions across positions and tests a nonlocal law for recurrence, direct counting and exact marginalization on small groups.
