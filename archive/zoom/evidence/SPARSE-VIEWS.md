# Can extra reading replace the missing book embeddings?

[Selection rules](../SPARSE-VIEWS.md) · [Validation](../results/sparse_validation.csv) · [Sealed choice](../output/sparse-choice.json) · [All results](../results/sparse_summary.csv) · [Equal cost](../results/sparse_prices.csv) · [Mixture endpoints](../results/sparse_mixtures.csv)

**None of the 195 tested strategies without book embeddings met the evidence target.** The selected system found the entire supporting phrase in 2,552 of 5,400 views. It needed 2,682. The highest result across all five search methods and all tested reading choices was 2,613. Even with hindsight and up to 32 neural reads per question this missed by 69.

### What the user would see

The short quotation has 48 words. Zooming out adds surrounding context up to 112 and then 224 words. An earlier word can never disappear. Count a success at each width only if the actual delivered characters contain the complete lowercased target in a single original passage. The three widths get equal weight. On the 60 books, the respective physical limits from the available material were 1,271, 1,494 and 1,501 possible matches. They are the same for every method.

| Location and reading policy | 48 | 112 | 224 | Total | Neural input tokens |
|---|---:|---:|---:|---:|---:|
| Selected product rule | 619 | 890 | 1,043 | 2,552 | 1,221,029 |
| Earlier pair law, chosen one-round rule | 640 | 897 | 1,055 | 2,592 | 1,539,150 |
| Earlier pair law, all 32 locations | 646 | 901 | 1,066 | 2,613 | 9,052,100 |
| Contextual embeddings, four reads | 654 | 928 | 1,102 | 2,684 | 1,120,855 |
| Contextual embeddings, two rounds | 663 | 941 | 1,121 | **2,725** | **735,660** |

The selected product rule recovered 178 matches missed by the older exhaustive reader and lost 362 it had. The difference was −3.41 percentage points [−5.06, −1.83]. The best observed results among fixed counts were 2,554 at 22 reads for the two BM25 signals, 2,588 at 15 for box, 2,601 at 18 for product, 2,581 at 28 for both laws and 2,613 at 32 for the pair method. These are exploratory upper observations. None was chosen as the primary result.

### What was fitted and what was withheld

The [five search methods](SPARSE.md) generated 480,000 possible question and region readings across all 100 books. The [collector](../experiments/sparse_capture.py) issued the 141,305 distinct readings once, consuming 22,166,230 unpadded input tokens. Reuse across comparisons receives no service credit. Thirty small predictors were fit on 24 books, six per method. For unobserved and observed regions separately, two predict how likely a phrase midpoint is and a third predicts an extent. The [training bill](../results/sparse_fit.csv) and [identity of every fitted set](../results/sparse_weights.csv) are public.

None of 1,695 validation alternatives reached the required 700 of 1,440. The fallback chose the highest evidence count and broke ties by input. The product rule reached 675, took at least one and at most eight regions, and read every candidate within three initial score units of the first up to that cap. It makes the decision before receiving any replies. We fixed the policy identities on the 16 validation books. We then sealed the 60-book [candidate views](../SPARSE-TEST-VIEWS.sha256) before [grading](../SPARSE-TEST-HITS.sha256). Of 891,000 possible fixed views, many shared physical locations. Each of the 24,713 distinct question and display combinations was checked against the text. All variable decisions were checked against an implementation that requests replies as it goes.

The 195 alternatives comprise 165 fixed counts including zero, 15 variable policies selected on validation and 15 transferred from the earlier dense experiments. This is a finite comparison. Other learned representations or policies could do better.

### Compare three different questions about the cost

The strongest fixed reader in the enlarged set of 230 fixed controls found 2,737 matches. The stricter one-point floor therefore rose by one match to 2,683. The cheapest fixed count passing either criterion still uses four reads with contextual vectors. Allowing an independent random mixture of any fixed readers costs 1,102,971 tokens in expectation for 2,682 matches, or 1,111,913 for 2,683. The first mixes two and four reads, using four with probability 0.9683. No sparse-only method sets either price.

- At the **same input** as two-round dense reading, the best fixed mixture gets 2,641 expected matches. Adaptive reading adds 1.56 points [+0.92, +1.97].
- At the **same minimum quality**, fixed mixtures require 1.50× the input of that two-round method [0.83, 1.97]. The twofold goal fails.
- At **exactly 2,725 expected hits**, a mixture of five and seven reads requires 1,945,693 tokens, or 2.64× [1.68, 4.45] conditionally. In 2,051 of 10,000 resampled collections no mixture could reach the adaptive result. Reporting the 2.64× figure as a reliable doubling would be misleading.

All three comparisons use [the same underlying procedure](DEFER-PRICES.md), with two orders for the contextual reader and five additional rankings, and independent linear program checks. They price tokens seen by the joint reader. They exclude the work of writing a book, embedding questions and extracting the text. The [accelerated book writer](SPARSE-WRITE.md) changes the case for saving preparation. The [live protocol](../SPARSE-LIVE.md) tests that change separately.
