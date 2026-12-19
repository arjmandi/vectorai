# Can nearby word matches identify the right source?

**A new token matcher raised source accuracy from 87.95% to 89.46% on SQuAD and from 58.93% to 61.50% on AdversarialQA.** With a single full read, answer F1 improved by 1.10 and 0.88 points. Most of the gain was already present when we gave the model individual word similarities. Measuring joint locations improved the estimated probabilities, with little additional change in the final choices.

[Training plan and related work](../GATHER.md) · [Position experiment](../GATHER-FIELD.md) · [Gradient derivation](../THEORY.md#696-a-gradient-for-evidence-from-other-words) · [Scores](../results/gather_summary.csv) · [Paired uncertainty](../results/gather_paired.csv) · [Rebuild](../REPRODUCE.md#hq-compare-the-locations-of-different-question-words)

## What is stored and what equation does it solve?

A small model reads frozen question and paragraph token states. It projects each word to a unit vector of length 64. Its first score adds each question word's best match to any word in the passage with a learned importance. This is a weighted form of [late interaction](https://arxiv.org/abs/2004.12832). The model scores all eight earlier proposals, with no correct paragraph or reference text supplied.

For a new question, a word such as a name might match several places in the paragraph. We distribute that word's importance among them. For each word we solve a differential equation driven by the **other words'** possible locations. Its solution is the exact gradient of a pairwise proximity score in this model. The value is higher where those other words have nearby matches. For each of three distance scales we calculate mean proximity, variation between the words and support near the proposed answer. The same model also receives the old lexical clues. A separate tree estimates the probability of a correct source. At this stage we supply one ordinary full read of the predicted source, so any improvement comes from finding a more useful passage.

## What changed on real questions?

| Reader | SQuAD source % | SQuAD F1 | Adversarial source % | Adversarial F1 |
|---|---:|---:|---:|---:|
| Original retrieval | 81.76 | 77.16 | 56.43 | 24.36 |
| Original locator order | 87.64 | 82.34 | 58.63 | 25.55 |
| New weighted maxima alone | 85.88 | 80.74 | 58.87 | 25.17 |
| Earlier word-count model | 87.95 | 82.61 | 58.93 | 25.59 |
| Add independent similarities | 89.40 | 83.62 | 61.37 | 26.53 |
| Also compare the strongest positions | **89.59** | **83.88** | **61.60** | 26.41 |
| Fixed-radius comparisons | 89.42 | 83.76 | 61.43 | 26.47 |
| **Two-sided gradient** | **89.46** | **83.71** | **61.50** | **26.46** |

The gradient model chose **9,456 of 10,570** sources correctly on SQuAD development, compared with 9,296 for the earlier word model. The gain was +1.514 percentage points [1.077, 1.927] and the single-read answer gain was +1.104 F1 points [0.709, 1.494]. On AdversarialQA the counts were 1,845 and 1,768 of 3,000, with gains of +2.567 [1.702, 3.520] and +0.875 [0.421, 1.385] respectively. There were 10,263 and 2,324 correct addresses available in the eight proposals. Changing their order cannot recover the missing addresses.

Compared with the same vectors without joint positions, source accuracy changed by only +0.057 [−0.185, 0.290] and +0.133 [−0.349, 0.561] percentage points. Mean squared probability error across proposals fell by 0.000300 [0.000099, 0.000498] and 0.000684 [0.000240, 0.001097]. Neither reduction held clearly against the fixed-radius or peak-position versions. These are exploratory 95% intervals from 20,000 paired article resamples. All panels have featured in earlier work.

## A weaker overall reader catches different mistakes

On the 153 SQuAD questions where the original locator put the correct source fourth through eighth, the old word model selected **zero** correct addresses. The gradient model found **18**. The new weighted maxima used alone found **48**. Their answer F1 scores were 12.68, 21.83 and 31.69. A wrong paragraph can still contain matching words. The exhaustive answer scored 42.26. On the 174 adversarial hard questions the analogous correct counts were 0, 13 and 33. The new raw word matcher deserves consideration as an independent proposal, especially when it disagrees with the combined ranking. A reader cannot identify the hard group directly because membership requires the correct address.

The 3,072 design questions showed the same tension. The combined gradient model found 2,770 sources correctly versus 2,715 for the old word model. The raw matcher alone found 17 of the 60 hard sources, while the combined model found five. The best order on average can still leave useful alternative evidence unread.

## What it costs

The [49,665 learned parameters](../output/gather.safetensors) took 272.47 seconds to fit and select on one lower-priority CPU thread using precomputed states. Each of four passes used 37,273 training questions and two alternative paragraphs per question. The [third pass](../results/gather_select.csv) won on the tuning rule, tying the fourth at 1,791 of 2,048 sources correct. Twelve [calibration fits](../results/gather_models.csv) took another 78.90 seconds in total. The earlier encoder, search ranker, locator and training of their components are additional costs.

For SQuAD the extra signed-byte vectors use 20,905,920 bytes, before addresses and the existing index. Rounding changed 40 first choices of the raw matcher. Preparing all three sets of spatial features together on CPU took 9.86 seconds on 84,560 candidate paragraphs, with projected states already in memory. That run computes several unused comparisons. It excludes the cost of the original encoder, paid verifier and retrieval. The [timings](../results/gather_timing.csv) do not establish any whole-reader speedup.

An independent dense implementation checked 64 sampled passages per panel and on tuning. Its largest absolute feature difference was below $3.4\times10^{-6}$. Permuting the stored document vectors preserved the independent summaries up to numerical slack, while changing the mean proximity by about 0.044 in absolute value on the SQuAD sample. This checks sensitivity to position. It does not show that the model interprets word order, negation or causal roles correctly.
