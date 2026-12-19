# Can a short account keep both the story and its distinctive clues?

**Partly.** Over 467 chapters, the new rule improved automatic identification by **2.49 percentage points** relative to the earlier chapter specialist. Its change in ordered word overlap was only **−0.09 points**. We had asked for at least four points on identification while losing at most half a point on overlap. The second requirement held up under paired book resampling. The first failed even at the sample mean.

[Design](../EMPHASIS.md) · [Earlier finding](PORTRAIT.md) · [Proofs](../THEORY.md#713-the-cost-of-keeping-a-word-in-view) · [Writer](../src/emphasis.py) · [Rebuild](../REPRODUCE.md)

## Two jobs for a short account

A reader who knows an event might need a clue to **find** its chapter. A reader who has yet to read that chapter might want its **main account**. We cannot directly measure the second experience here. We measure how much of a human account appears in the same word order using ROUGE-L. For the first task, a separate MiniLM encoder matches each human account to the most similar chapter in its book using just the words on display. A second test uses BM25 on those same words.

The main writer protects half of the earlier specialist's lexical occurrences, identified by original positions. It selects intact passages that fulfill this promise with the fewest displayed words conditional on earlier choices. A passage can contribute both to earlier and later promises. With its remaining allowance, the writer favors passages that are important to the specialist or distinguish the chapter from its rivals. It computes the second score by solving an equation for the remaining overlap with each rival. A repeated clue retains 35% of its previous influence. All three views display the original words in source order.

| Words allowed | Identification, specialist | Identification, new | Change and 95% interval | Ordered overlap, specialist → new |
|---:|---:|---:|---:|---:|
| 64 | 37.57 | 42.44 | +4.88 [0.38, 10.12] | 11.82 → 11.64 |
| 144 | 44.91 | 47.23 | +2.32 [−4.14, 8.92] | 14.63 → 14.59 |
| 256 | 57.29 | 57.57 | +0.29 [−6.01, 6.85] | 15.63 → 15.59 |
| **Mean** | **46.59** | **49.08** | **+2.49 [−1.22, 7.32]** | **14.03 → 13.94** |

The three widths receive equal weight, as do the 15 test books. Within each book we average by chapter and, within chapters, across a total of 949 descriptions. Scores are on a scale of 100. Intervals use 10,000 paired book resamples. For the joint test, each lower limit uses the 2.5th percentile. Changes in identification and ordered overlap had lower limits of −1.22 and −0.18 points respectively. No width passed both lower limits. On the other 19 books used for validation, the corresponding means changed by +3.36 and −0.05. These collections had already been used for earlier comparisons.

[All widths](../results/emphasis_summary.csv) · [Paired changes](../results/emphasis_effects.csv) · [Targets](../results/emphasis_goals.csv) · [Per book](../results/emphasis_books.csv)

## What changes as the reader zooms in?

Across the test set, the new displays actually kept **82.36%, 87.15% and 91.83%** of the earlier specialist's lexical occurrences, or 82.02%, 86.90% and 91.66% of its whitespace words. Those are aggregate retention fractions. The per-chapter lexical minimum was 50%, 50% and 60.54%. Every earlier excerpt survives in the next view from the same writer. The smallest view averaged 63.59 words in 6.82 separate runs. The largest averaged 252.09 words in 18.05 runs. Fragmentation can be substantial.

Growing from 64 to 256 words raised mean identification by 15.13 points [7.48, 22.50]. Of 467 chapters, **155 improved, 262 tied and 50 declined**. The lexical judge lost credit on 43 chapters. Ordered overlap declined on 88. Keeping every earlier word does not control the effect of added words on a representation, its competitors or an overlap score's denominator.

The proof of [future feasibility](../THEORY.md#714-when-is-a-present-opening-safe-for-all-future-levels) prevented no extra choices in the main rule. It mattered when the protected fraction rose from one quarter to three quarters. At 144 words it blocked 29 candidate additions across 19 test chapters. A [guarantee on ordered overlap](../THEORY.md#715-what-a-retention-promise-implies-about-word-overlap) was also checked for every description. It gave a mean floor of only 7.38 points for the primary displays.

[Retention](../results/emphasis_retention.csv) · [Individual reversals](../results/emphasis_changes.csv) · [Position records](../output/emphasis-positions.npz)

## What did the equation contribute?

| Method, mean over widths | MiniLM identification | BM25 identification | Ordered overlap |
|---|---:|---:|---:|
| Earlier specialist | 46.59 | 54.13 | 14.03 |
| Clues, count once | 47.29 | 66.18 | 11.91 |
| Clues, discount repeated terms | 51.55 | 67.18 | 12.13 |
| Direct sum, same discount | 49.73 | 68.94 | 12.27 |
| Half protected, direct sum plus specialist | 49.61 | 60.19 | 13.81 |
| **Half protected, overlap equation plus specialist** | **49.08** | **56.83** | **13.94** |
| Entire chapter, mean of 2,679 words | 63.49 | 79.82 | 9.81 |

Discounting repeat mentions instead of ignoring them improved MiniLM identification by 4.26 points [1.27, 8.09] when using only clues. The simpler sum also gained 2.90 points. The extra improvement attributable to the interaction with the equation was **1.37 points [−2.24, 5.56]**. Comparing the discounted versions directly gave +1.82 [−2.56, 6.61]. That leaves a large range of possible effects.

With half protected and the same specialist bonus, the equation scored 0.53 points lower on MiniLM [−3.24, 2.67], 3.36 lower on BM25 [−6.85, −0.50] and **0.13 higher** on ordered overlap [0.07, 0.20] than the direct sum. The two lookup methods reward different choices. Removing the specialist bonus while keeping the same protection gained 2.45 MiniLM points at a loss of 0.93 overlap points. These are exploratory comparisons among 21 policies. The results favor keeping a choice between finding a chapter and reading its account.

## Audit and cost

The writer constructed all three levels for all 978 chapters across 34 books before using the outside descriptions in this experiment. Prior displays were rebuilt from their original positions or checked against the earlier displayed words. Repeated identification decisions agreed in every reported comparison. Small differences in neural similarity scores are recorded in the [audit](../results/emphasis_audit.csv).

Across the 15 test books, preparation, all 21 writers and their checks took 28.21 seconds. The selection phase of the main rule took 1.03 seconds within that total. The three bit masks for one writer took 33,132 bytes before container overhead. These masks address 88,301 units in a separate source of 1,232,884 words. Source data, boundaries, earlier model fitting and the external judges cost extra.

[Timing](../results/emphasis_cost.csv) · [Per rule](../results/emphasis_times.csv) · [Judges](../results/emphasis_judge.csv) · [Public replay](../experiments/emphasis_report.py)
