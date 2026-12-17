# Can an earlier answer be better than the last one?

[Plan fixed before testing](../VANTAGE.md) · [Earlier selection](COUNCIL.md) · [Aggregate results](../results/vantage_summary.csv) · [Paired uncertainty](../results/vantage_effects.csv) · [Reproduce](../REPRODUCE.md#ix-compare-a-shorter-article-cache-with-stopping-on-each-question)

**Yes, on a second set of texts.** A vote at layer 28 of a 36-layer language model answered **446 of 534 questions correctly**, compared with **431** for the original model. It used 22.22% less article memory and took 458.97 seconds, including writing each article once, compared with 591.59 seconds. This is a useful quality gain at lower cost than the full model. A simpler layer-28 reader took 458.31 seconds. The vote's advantage at this depth was in accuracy. None of the tested readers achieved the twofold goal against the quickest qualifying alternative.

## What was transferred

On 86 Gutenberg stories, a [previous comparison](COUNCIL.md) had identified a particularly good early answer. Looking through many depths and policies on the same material can exaggerate its advantage. We took the already fitted rule, froze the depth and every parameter, and evaluated it on **all 29 non-Gutenberg articles** in the [QuALITY](https://github.com/nyu-mll/quality) development release. There were 192 difficult questions. Each request asks for one of four letters. The quantized model, article prompts, answer order and suffix formatting stayed the same. No calibration used the new sources.

For each article we prepared a new layer-28 memory and an independent 36-layer one with Qwen3-4B-Instruct-2507. The smaller writer never visited the upper eight blocks. Every one of the **5,226,504,192** overlapping scalar key and value entries matched exactly. The total storage over the 29 separate caches fell from 12.52 to 9.74 GiB. These figures sum the article caches. They exclude model weights and do not measure simultaneous peak memory.

The fixed vote uses seven forecasts available at layer 28, based on the projected answer scores, their history, the current hidden representation and changes between layers. The fitted vote was trained to match human answers. It uses no later responses. The primary adaptive policy is different. It carries a probability distribution over the four choices forward, accumulating evidence from the forecasts and their changes. It requests a deeper block until its confidence crosses a threshold learned to reproduce the **model's final answer**. The update has an [exact solution](../THEORY.md#780-learning-a-causal-path-of-opinions). The simpler vote makes no claim that a differential equation is needed for the gain.

## Timing every decision

We wrote 91,143 prefix tokens per writer and processed 45,725 question and option tokens per reader. Timings include the corresponding writer once per article and independent question calls thereafter. Methods were shuffled for each request. The table separates answer quality, agreement with the full model and elapsed seconds.

| Individual reader | Right / 534 | Hard / 192 | Repaired | Spoiled | Same as full | Write | Read | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full 36 | 431 | 140 | 0 | 0 | 534 | 347.06 | 244.53 | 591.59 |
| Full, small projection | 431 | 140 | 0 | 0 | 534 | 347.06 | 244.54 | 591.60 |
| Raw at 28 | 431 | 139 | 32 | 32 | 461 | 267.87 | 190.45 | 458.31 |
| Single change forecast at 28 | 432 | 141 | 7 | 6 | 517 | 267.87 | 190.65 | 458.51 |
| **Human vote at 28** | **446** | **147** | **31** | **16** | 477 | **267.87** | **191.10** | **458.97** |
| Adaptive probability flow | 430 | 140 | 0 | 1 | 533 | 347.06 | 188.09 | 535.15 |
| Flow without changes | 430 | 140 | 1 | 2 | 530 | 347.06 | 185.55 | 532.60 |
| Current votes alone | 431 | 141 | 3 | 3 | 526 | 347.06 | 191.85 | 538.91 |
| Stop on the raw forecast | 429 | 139 | 0 | 2 | 532 | 347.06 | 208.93 | 555.99 |

The vote raised accuracy from 80.71% to **83.52%**, a difference of **+2.81 percentage points [0.56, 5.09]**. Its hard score rose from 72.92% to 76.56%, **+3.65 points [−0.46, 8.14]**. The hard comparison remains uncertain. Ten other disagreements changed a wrong answer to another wrong answer. The vote also gained 2.62 points [0.56, 4.71] over the single change forecast on the same memory, while costing 0.45 seconds more for all 534 questions. It improved the number right on 12 articles, lost on four and tied on 13.

| Source in the release | Articles | Questions | Full right | Vote right | Flow right |
|---|---:|---:|---:|---:|---:|
| Slate | 19 | 351 | 280 | 290 | 279 |
| Short and long stories | 6 | 112 | 92 | 99 | 92 |
| Open access | 3 | 53 | 42 | 41 | 42 |
| Free Souls | 1 | 18 | 17 | 16 | 17 |

The adaptive rule preserved **533 of 534** final answers, including every difficult answer. It exited once at depth 20, 191 times at 24, 277 times at 28, 22 at 30, seven at 32, three at 34 and 33 at 36. Mean depth was 27.22. It was **1.300× [1.285, 1.315]** faster than the full model after writing and **1.105× [1.098, 1.113]** faster including preparation. Because the rule sometimes uses layer 36, it still paid for the whole [article memory](../THEORY.md#796-the-last-layer-a-reusable-memory-must-reach). The version without changes met both sample criteria in less time, although it changed four final choices.

## Can sharing the field across questions help?

We combined up to eight queries per call into 86 batches. Each question sees the shared prefix and only its own earlier tokens, using its original positions. [The attention potential and its derivatives](../THEORY.md#797-a-single-attention-field-for-independent-suffixes) are unchanged in real arithmetic. On all 79 batches with siblings, changing neighboring requests without changing shapes left the tested 36-layer letter scores bitwise identical. The batch shape itself can still change numerical results.

| Grouped reader | Right | Hard | Decisions changed by grouping | Helped / hurt | Read seconds | Total seconds |
|---|---:|---:|---:|---:|---:|---:|
| Full, small projection | 430 | 141 | 3 | 1 / 2 | 206.67 | 553.72 |
| Single change forecast | 434 | 143 | 4 | 3 / 1 | 160.82 | 428.69 |
| Vote | 442 | 144 | 12 | 4 / 8 | 161.30 | 429.16 |

The packed vote was 1.516× faster than native serial inference on already prepared articles and 1.378× faster including preparation. The fairer comparison to the packed change forecast was **0.999×** including preparation. Neither the masks nor numerical agreement on sibling perturbations guarantee that batching keeps the individual decisions. Queue waiting time was excluded.

## How much reuse would make this twofold?

Write $W$ once. Repeat a mix of requests costing $R$ each time. The total is $W+tR$. A reader can halve another's time only if $t(R_{\rm other}-2R)\ge 2W-W_{\rm other}$. For the vote compared with the native model the right side is positive, while the coefficient of $t$ is negative. The same holds for the adaptive rule and the packed vote. **Even unlimited reuse cannot produce a factor of two at these rates.** Against the fastest alternative satisfying the human criterion, the serial vote achieved 0.999× [0.998, 1.161]. Under the model-agreement criterion, the corresponding value for the adaptive flow was 0.995× [0.993, 1.041]. [Crossover calculations](../results/vantage_crossover.csv) · [All comparisons](../results/vantage_challenge.csv) · [Reselected competitors](../results/vantage_winners.csv).

## What the evidence supports

The primary human comparison allowed up to a one-point loss both overall and on difficult questions. The separate prediction criterion required at least 99% agreement with the native decisions. The vote passed the human criterion and missed the prediction criterion. The adaptive flow passed both. Among packed prediction controls, only the full small projection passed on the sample. With it held out as the reader of interest, there was no other qualifying packed comparator in the original sample, and only one in 10,000 resamples had one. We leave undefined ratios empty.

These are 10,000 paired article resamples with seed 271984, with both question sets held together. The fastest eligible competitor is reselected inside each resample. The intervals condition on the actual timing observations. We used one local device, one model, a narrow answer task and 29 articles from a public validation release. Pretraining overlap is unknown. This does not establish a general generation gain, a latency guarantee across devices, or a way to dispense with the text.

[Unlabeled delivery receipts](../VANTAGE-DELIVERIES.sha256) preceded grading. We checked all 4,806 serial choices and stopping depths against separate trajectories. [Per-article totals](../results/vantage_books.csv) are public. The [overhead table](../results/vantage_overhead.csv) separates model startup, replay and the 610.53 seconds of diagnostic perturbations from the time of each service. Timings include model computation on prepared tokens. The caller's tokenization, loading inputs and model training are excluded.
