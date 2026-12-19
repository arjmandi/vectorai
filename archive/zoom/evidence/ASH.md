# Can we fill missing positions after reading only some words?

[Study](../ASH.md) · [Trial data](YEW.md) · [Choices](../results/ash_choice.csv) · [All outcomes](../results/ash_summary.csv) · [Paired uncertainty](../results/ash_differences.csv)

**Filling in missing scores moved answer F1 from 82.995 to 83.006.** The estimated difference was +0.011 points with a 95% paired article interval of −0.081 to +0.098. The primary comparison failed. There was a clearer improvement in one probability error, but it barely changed which words the reader returned.

## What the equation changes

A small model forecasts a start and end score everywhere. The shortened reader then supplies better evidence on selected words. We solved a one-dimensional heat equation on the difference between the two signals with observed corrections pinned at retained words. The solution extends the corrections across the holes. An extra decay term can let the original forecast take over at a distance. The candidate with the largest combined score determines the returned passage. Labels and the original full reader's scores are unavailable at this stage.

On the first 2,048 questions, the best heat adjustment for the quarter reader used decay 1/4 and allowed total probability on the omitted set to change. The strongest ordinary alternative retained just the paid scores, also the unmodified baseline. The two planned comparisons thus reduce to one. We fixed those choices and repeated the test on the second 2,048 questions across 48 articles. All eight candidates were charged for each method. The method is a diagnostic for predicting missing words.

| Quarter reader | F1 on human answers | Mean total variation from full endpoint laws | Candidate spans matching the full reader |
|---|---:|---:|---:|
| Retained words only | 82.995 | 0.37870 | 8,523 |
| Constant mean correction | 82.995 | 0.36039 | 8,522 |
| Closest retained word | 82.829 | 0.38621 | 8,319 |
| Selected heat correction | 83.006 | 0.36914 | 8,513 |
| Full original reader | 86.146 | 0 | 16,384 |

The paired interval for the change in total variation of the heat method against the unmodified reader was −0.01269 to −0.00688. A simpler constant correction reduced the observed error further. A better approximation to the teacher's whole probability distribution need not improve the winning quotation.

## Where the forecast breaks

Of the 16,384 question and candidate pairs, 14,842 retained **both** original answer endpoints. The shortened reader still changed the answer on 6,319 of those. Another 1,542 lost one or both endpoints. Of 7,861 differences, 80.4% occurred with both endpoints available. Shortening context changes the scores on surviving words. These counts include wrong paragraphs. They diagnose differences from the teacher and do not assign blame for individual human answer errors.

The selected heat extension proposed a previously unavailable endpoint on 111 pairs. It restored two missing teacher spans, lost twelve formerly matching spans and ended with ten fewer matches. With the correct source specified for the 1,995 questions whose source was retrieved, F1 moved from 87.302 to 87.289. Against human references on the complete search, the same correction changed the eighth reader from 78.936 to 78.938 and the half reader stayed at 85.584. No result here demonstrates a reason to run this extra equation during service.

[Choosing what to pay for](PEAR.md) changes the number and depth of exposures. [Choosing the words from the final scores](../PLUM.md) instead holds both the paragraph and eligible endpoints fixed and changes how we estimate the best answer.
