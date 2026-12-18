# Can the trained reader transfer to English articles from TyDi QA?

[Protocol](../GINGER.md) · [Prediction lock](../GINGER-LOCK.md) · [Source and byte rules](../GINGER-SOURCE.md) · [Choices](../GINGER-DECIDE.md) · [Reproduction](../REPRODUCE.md)

**Of the answers issued, 43.73% were exact after training, up from 33.07%. Many more questions went unanswered.** The trained field returned 263 short answers to 1,031 requests, down from 378 for the original field. It got 115 exactly right, down from 125. Its short-answer F1 rose by an inconclusive 1.19 points. Giving credit for partial byte matches, F1 fell by 4.99 points [−8.70, −1.29]. A direct rule on the original reader beat both.

## A transfer test with no supplied passage

Use every English example in the [pinned primary validation split](https://huggingface.co/datasets/google-research-datasets/tydiqa/tree/da78f23f9119363459acbaf46bf89426ff26c259/primary_task). There are 1,031 requests on 929 normalized titles, including one repeated question. The complete sources have 4,776,756 words and 53,555 candidate passages. Each reader made the same 14,851 neural calls. Decisions used their respective Natural Questions calibrations. Both readers' source choices and the two display menus were sealed before grading. No threshold or policy was fitted on this transfer set. Training and earlier article overlap checks are limited to the data listed in the [protocol](../GINGER.md). Pretraining overlap remains unknown.

The 711 requests on 668 titles with neither a title nor question match to those sources are reported separately. The other 320 remain in the main result. This local English-only experiment has a fixed threshold. It does not reproduce an official leaderboard.

## Answer addresses

At least two nonempty votes establish answerability separately for passage and short answers. Accept any eligible alternative. There are 597 eligible passages and 579 eligible short-answer questions. Of the latter, 499 admit a literal answer and 84 a verdict, with four allowing both. The exact score counts the right UTF-8 byte interval or an accepted verdict. The [byte overlap score](https://github.com/google-research-datasets/tydiqa/blob/master/tydi_eval.py) also credits partial span overlap. Both F1 scores divide twice the sum of match credits by the number issued plus the number answerable. The trimming control changes the predicted byte ends only. It never lets a display spend fewer words.

| F1 on all requests | Original field | Trained field | Best direct | Trained minus direct, 95% interval |
|---|---:|---:|---:|---:|
| Passage index | 48.61 | 49.16 | 50.11 | −0.95 [−4.55, −0.17] |
| Exact short answer | 26.12 | 27.32 | 31.69 | −4.37 [−7.97, −1.63] |
| Short answer with byte overlap | 35.01 | 30.02 | 41.39 | −11.37 [−15.14, −7.62] |
| Exact after trimming | 31.35 | 27.55 | 36.62 | −9.07 [−12.97, −5.26] |
| Byte overlap after trimming | 35.29 | 30.03 | 41.63 | −11.60 [−15.40, −7.83] |

The field used `field_half`. The direct passage winner was `original_average_product`. The direct short-answer winner was `original_direct_product`. On the 711 disjoint requests, exact short F1 was 26.67 versus 31.65 [difference −9.53, −1.72], and byte overlap was 29.12 versus 41.70 [−17.41, −7.91].

**Where the losses enter.** Of 499 literal-answer cases, 490 retained an appropriate parent and 483 a crop. Only 287 had an exact answer expressible at whole-word boundaries under the tested rules. Trimming raised this to 451. The trained proposal list contained an acceptable address in 247 and 352 cases respectively. Yet of 217 literal answers it actually issued, 88 were exact at word boundaries and 89 after trimming. The issue therefore extends beyond punctuation. The reader also missed 383 eligible short questions through abstention. The original direct winner issued 557 answers, including 153 false alarms on unanswerable cases. All these errors count.

[Answer supply](../results/ginger_supply.csv) · [Issuance and correctness](../results/ginger_qa.csv) · [Answer intervals](../results/ginger_qa_paired.csv)

## What reached the screen

The original transfer design used the trained `three_average_half_mixed_joint` screen. Its own pinned proposal uses `average_half`. We also evaluate the independently frozen `field_half` on exactly the same words. Complete human words and exact predicted addresses are distinct tests.

| Among 1,031 requests | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Visible complete human answer | 321 | 383 | 432 |
| Best direct by width in this menu | 347 | 395 | 437 |
| Whole accepted source passage | 50 | 204 | 399 |
| Both answer and its associated passage | 43 | 179 | 346 |
| Visible correct literal address, own rule | 79 | 85 | 90 |
| Visible correct literal address, independent rule | 79 | 84 | 87 |

All three views preserved their earlier words and passed the specified wide cue check. This mechanical test cannot guarantee preservation of meaning. The mean coverage difference against the direct menu was −1.39 [−2.61, −0.90] points. Even restricting direct rivals to nested views with the same guard, the gap was −0.48 [−1.52, −0.36]. On the 711 disjoint cases the full gap was −1.59 [−3.14, −1.06]. These paired intervals use 10,000 normalized-title draws and reselect the rival on each. All widths, simultaneous checks and overlap panels are retained. The [larger comparison](TARRAGON-ENGLISH.md) below supersedes this one for judging the strongest direct menu.

[Screen statistics](../results/ginger_screens.csv) · [Screen intervals](../results/ginger_paired.csv) · [Prediction receipt](../GINGER-EVAL-PREDICTIONS.sha256) · [Grading receipt](../GINGER-GRADED.sha256)
