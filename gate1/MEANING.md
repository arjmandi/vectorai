# Can coupled dynamics recover who did what?

**Exploratory follow-ups to the [seven primary tests](REPORT.md).** At a cap of 2% of the statement text, a learned field of interaction coefficients raised the number of answers with their exact evidence from **65 to 879 out of 3,000**. The matched direct model recovered **877**. A change in the representation and training objective helped substantially. The experiment leaves almost no observed advantage for solving the differential equation on that measure. The comparison becomes unfavorable on new paired changes of meaning.

## Would more distant coupling fix the first model?

A useful check is to fit another writer after changing the interactions. Deleting a term from a fitted equation can break a solution even when a newly fitted equation without that term would be better.

| Equation refitted at equal bytes | Four-book response error ↓ | Roles with evidence | Negations with evidence | Compositions with evidence |
|---|---:|---:|---:|---:|
| Original nearest-neighbor ring | 8.722% | 4 | 60 | 1 |
| Fixed global mixing | 8.720% | 4 | 68 | 1 |
| Independent positions, coupled channels | 8.683% | 9 | 60 | 4 |

Each story column contains 1,000 questions. The novel positions in this particular response model are attention heads. In the story model they are statements. Deleting the spatial interactions after fitting raised novel error to 12.80%. Refitting with no spatial terms lowered it by 0.039 percentage points relative to the ring, with a paired 95% interval of [0.009, 0.069]. All three models still lost to static keys and values at 5.324% error. The fixed global operator mixes distant sites without learning which statements depend on one another. The [evolving attention experiment](NONLOCAL.md) addresses that limitation separately.

[Coupling design and proof](COUPLING.md) · [Novel scores](results/coupling-attention.csv) · [Question scores](results/coupling-semantics.csv) · [Paired uncertainty](results/coupling-comparisons.csv)

## Move the text into the interaction coefficients

In the [new equation](MODULATION.md) all records of one length begin at zero with the same initial derivative. The first difference between records enters through a matrix in the feedback term. Its signs vary over groups of four positions. At the tested rates this puts 18 or 19 binary coefficients in each group. The shared writer proposes them from contextual states, and a text-specific optimization improves them without reading test questions. There are no original tokens or stored values in the reader.

Compare the following at the original 3,073, 1,169 and 2,613-byte caps. The columns count answers for which the reported evidence locations and **every typed field** at those locations are also right. Each task contributes exactly 1,000 questions.

| Training goal and reader | Roles | Negation | Composition | Total |
|---|---:|---:|---:|---:|
| Original ring | 4 | 60 | 1 | 65 |
| State reconstruction, learned dynamics | 49 | 312 | 44 | 405 |
| State reconstruction, direct map | 160 | 383 | 138 | 681 |
| State and role loss, learned dynamics | 372 | 372 | 135 | 879 |
| State and role loss, direct map | 355 | 372 | 150 | 877 |
| Full projected states | 998 | 1,000 | 1,000 | 2,998 |

The paired gains of the last dynamic row over its direct counterpart, in percentage points, are +1.70 [−2.60, 6.00], 0 [−4.30, 4.30] and −1.50 [−5.30, 2.30]. All three intervals include zero. A difference of two questions in the aggregate cannot establish equivalence either.

The role-sensitive dynamic model also loses on full state reconstruction, with error of 78.64%, 69.91% and 70.39%, against 65.16%, 59.06% and 60.43% for the matched direct model. It has a 26,878-byte reader and a 90,130-byte writer per trained objective. The corresponding direct weights require 26,678 and 90,130 bytes. These are shared costs in addition to the records and the common projection and task interpreter. At a fixed fraction of the source length the number of signs still grows linearly. A change to a high-accuracy numerical reference changed 3, 1 and 4 answers for the role-sensitive ODE. Both versions of the equation are retained for audit.

[Training](MODULATION-FIT.md) · [Scores](results/modulation-scores.csv) · [Comparisons](results/modulation-comparisons.csv) · [Sizes and fits](results/modulation-records.csv) · [Numerical audit](results/modulation-audit.csv)

## If the words stay the same but the answer changes

The [paired test](PAIRS.md) builds two collections of 512 scenes each. Each paired scene contains the same bag of words, the same six questions and a different correct answer to **every** question. Each version has a separate 2,722-byte record. No version gets the other one as side information. Require the answer and all evidence to be right in both versions.

| Method | Role pairs | Negation pairs | Composition pairs | All 3,072 pairs |
|---|---:|---:|---:|---:|
| First ring | 0 | 0 | 0 | 0 |
| Interaction coefficients, role-sensitive | 10 | 207 | 10 | 227 |
| Direct coefficients, role-sensitive | 30 | 258 | 20 | 308 |
| Transfer-priority static code | 1,024 | 0 | 0 | 1,024 |
| Full projected states | 1,024 | 1,024 | 1,024 | 3,072 |

The dynamic reader changed its answer 2,368 times. Only **227** pairs were correct on both sides with their evidence. Sensitivity to editing and preservation of meaning are separate requirements. Against the matched direct model the deficit was 2.64 points [1.33, 3.94] from 10,000 resamples of the 512 paired scenes. The more accurate ODE audit also produced 227. The highly specialized static code illustrates how a good total can hide failure on two whole categories. The [original role task](PARTITION-RESULTS.md) already saturates with a specialized code, so these independent comparisons matter.

[Paired scores](results/paired-scores.csv) · [Uncertainty](results/paired-comparisons.csv) · [Record accounting](results/paired-records.csv)

## Implication for the purpose-conditioned writer

The loss chosen at write time changed what could be recovered. The large improvement on role questions came with higher state error. This gives a concrete reason to tell the writer whether it must preserve events, words or geometry. The stronger test is whether it can infer **which design will help on a new document** before trying every design. [Selection protocol](machine/STUDY.md)
