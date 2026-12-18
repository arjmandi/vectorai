# How much evidence reaches a reader learning from distractors?

**A wrong first passage is common.** On 10,946 training questions, 3,721 had an extractive answer. The first proposed crop made every component available on 1,665. Four crops reached 2,792 and a list of 16 reached 3,440. These are counts of training opportunities. A model still has to find the right words and decide when to abstain.

[Data plan](../ALMOND.md) · [Frozen source list](../experiments/almond_sources.json) · [Training comparison](../ALMOND-FIT.md) · [Previous supplied-passage fit](CUMIN.md) · [Why physical positions matter](../THEORY.md#975-exact-correction-for-repeated-exposure-of-a-source-address)

## The 17,136 incoming rows

We used 16 further training files from the original [Natural Questions collection](https://huggingface.co/datasets/google-research-datasets/natural_questions/tree/e8103d566bef4154c2c12b17c6095ec5275840cc/default). The 3,116,751,683 downloaded bytes were checked against their public SHA-256 values one file at a time. We blocked earlier CARAWAY pages and questions, the earlier short-answer development set and CUMIN diagnostic prompts. The exclusion sets cover 10,294 normalized titles, 12,112 questions, 10,734 page beginnings and 4,177 earlier development questions. The first applicable reason wins. Earlier titles excluded 4,351, reserved prompts or folds excluded 389 and duplicate questions removed two. The remaining 12,394 rows split by title into 9,695 training and 1,303 checking titles.

We identified overlaps with the existing CUMIN fit by hashing the tokenized question including its separators. A prompt match indicates potential prior exposure. There were 2,536 matches among the 10,946 training questions and 324 among the 1,448 held out for model selection. This diagnostic cannot establish independent generalization.

## What the supervision can and cannot tell us

The reader receives the same frozen 16-candidate shortlist as the full-page study. It gets neither a supplied correct passage nor the training annotation. A second pass in the capture code opens the spooled annotations only after computing the digest of each shard's model inputs. The annotation is a single human judgment. Source means the exact marked candidate is present with a readable crop. Complete means every text component is available within a single crop at legal word boundaries, before any answer length constraint. A match for one can fail the other.

| Group and event | Available in annotation | First crop | Through four | Through 16 |
|---|---:|---:|---:|---:|
| Training, marked source | 5,267 | 2,315 | 3,943 | 4,947 |
| Training, complete answer | 3,721 | 1,665 | 2,792 | 3,440 |
| Training, one component only in annotation | 3,336 | 1,527 | 2,519 | 3,111 |
| Checking, marked source | 672 | 289 | 490 | 630 |
| Checking, complete answer | 471 | 218 | 342 | 430 |
| Checking, one component only in annotation | 417 | 198 | 303 | 381 |

The training set includes 7,086 without a short annotation, 139 polar responses and 385 multi-part answers. Their checking equivalents are 958, 19 and 54. No page was empty after retrieval. The full training and checking stores contain 170,148 and 22,510 actual crops.

## How much duplicate exposure is there?

For gradient steps alone the sampler may replace the fourth crop with the earliest available complete positive, or a component if necessary, within the same 16. It did this 652 times. All 43,717 training crops together had 4,613,673 physical word appearances, at 4,551,259 distinct positions within their questions. A repeated position occurred in 2,264 training questions and a repeated positive endpoint in only 78. One question had a positive boundary in a second view without its complete component. The checking group contained 288 questions with repeated positions, 12 with repeated positives and one such boundary case. No checking crop was replaced.

This is why the comparison needs both a strong ordinary reader and a globally normalized reader. A correction that only changes duplicate scoring has a narrow direct opportunity, even though its training gradients could affect unrelated requests.

[Exclusions](../results/almond_exclusions.csv) · [Capture digests](../results/almond_panel.csv) · [Counts per shard](../results/almond_groups.csv) · [First four inputs](../results/almond_schedule.csv) · [Training labels](../src/almond_labels.py)
