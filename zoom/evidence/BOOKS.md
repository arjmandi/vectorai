# Can you zoom into a book and see the evidence?

**A literal zoom works today. A reliable semantic zoom still needs a way to find the last missing piece of evidence.** Across 19 held-out novels, one ranking opened at eight paragraphs found at least one marked passage 94.16% of the time. It found every required passage 38.67% of the time. Looking at the first number alone would have given the wrong answer to the design question.

[Try the four books offline](../output/Vectorai-Zoom.html) · [Study overview](../README.md) · [Run the comparisons](../REPRODUCE.md) · [Mathematics](../THEORY.md)

## 1. A working zoom with exact positions

Search *Alice's Adventures in Wonderland* for **wine tea**. These two views come from one search over an already compiled book.

> Alice looked all round the table, but there was nothing on it but tea. “I don’t see any wine,” she remarked.

At 39 words, the 21 earlier words keep their original positions. New material can appear on both sides.

> “Have some wine,” the March Hare said in an encouraging tone. Alice looked all round the table, but there was nothing on it but tea. “I don’t see any wine,” she remarked. “There isn’t any,” said the March Hare.

The larger view resolves whether the wine is simply out of sight. A generic picture with more arrows could still miss that last sentence. The [reader](../CATALOG.md) ties the question to the source chapter, word coordinates and rewards for keeping evidence together. The whole-block setting waits for a complete group of sentences. Exact word limits can expose a partial clause. Changing focus to another chapter requires an explicit policy for retaining the earlier selection. The [budget analysis](../PROMISE.md) shows when the requested transition is impossible.

The reader can open a previously compiled record without calling a language model. It retains the complete normalized text. The four demo volumes are illustrations. Training exposure to those texts is possible. Tests of chapter retrieval and new narrative questions use separate panels.

## 2. How small can the learned part of an index get?

Given a human-written synopsis, identify its chapter within the correct book. [BookSum](https://aclanthology.org/2022.findings-emnlp.488/) supplies the source descriptions. Test 949 requests on 467 aligned chapters in 15 books. Scores weight books equally, then average the comparisons within each book. A common title is supplied. This is a more specific task than answering a free question about a library.

The [full-vocabulary score](../SURPRISE.md) multiplies the query and chapter term counts after logarithmic scaling, with larger weights for rarer terms. Divide by the forecast standard deviation of accidental matches with an unrelated description. With this formula, **one scalar per chapter** is the only learned book-specific quantity needed on top of the source counts. The model learns how much evidence a long or unusually repetitive chapter should need to win.

| Test | Result | What it establishes |
|---|---:|---|
| Full descriptions | [92.86% vs 89.55%](../results/recognition_test_diff.csv) | +3.31 points over TF-IDF, paired 95% interval +1.62 to +5.51 |
| First 24 words | [53.35% vs 50.26%](../results/recognition_test_short_diff.csv) | Much harder. A small relative advantage survives truncation |
| Same term weights, simple normalizer | [92.86% vs 92.28%](../results/normalization_test.csv) | +0.57 points, interval −0.11 to +1.40. The specific learned denominator has uncertain incremental value |
| 144 entries per chapter | [89.70% at 24.70% of full postings](../results/recognition_test.csv) | A different validation-selected sparse rule is competitive with full TF-IDF |
| Delete one third of posting reads using a bound | [0 changed winners](../results/threshold_test.csv) | 32.73 μs per query vs 2.95 μs scanning everything on this small in-memory index |

The last comparison uses integer score tables. Reducing accesses helps only if the skipped work costs more than tracking the bound. Here the direct scan wins.

[Storage measurements](../results/pocket_test_storage.csv) include a 3.73 MB source archive for 1.23 million words. A materialized search index adds 3.09 MB. Rebuilding counts at load time allows a 21,367-byte side file with a book-specific lexicon, or a 1,459-byte side file if both ends share a stemmer. The latter preserved all 949 full-description choices in this test. The browser uses the offline lexicon variant, which reached [91.97%](../results/pocket_test.csv). Neither number is the size of a recoverable book. The archive, vocabulary rules and load-time reconstruction are necessary.

## 3. New questions about complete novels

The [NovelHopQA paper](https://aclanthology.org/2025.emnlp-main.1328/) describes a balanced 4,000-question task. The [pinned public release](https://huggingface.co/datasets/abhaygupta1266/novelhopqa/tree/c642bf8ab04edcc23441b179799a0984a8a49eee) contains 4,345 generated questions across 44 title labels. The benchmark authors marked evidence in one to four paragraphs. We measure retrieval of **those paragraphs**. Another answer with different valid evidence can be counted wrong. No claim follows about free-form answer quality or a paper leaderboard.

- Fit on 16 books and choose policies on eight. The 20 remaining title labels contain 1,953 requests. The input supplies one question and the corresponding collection, with no answer, paragraph order clue from the released labels, original keywords, hop count or evidence labels.
- The [smaller task](../NOVELHOP.md) uses all distinct evidence paragraphs associated with a given title. These are challenging distractors, yet the pool excludes most of the novel. The [full task](../VOLUME_TEST.md) searches complete Project Gutenberg editions. The [edition inventory](../results/volume_inventory.csv) covers 186,623 nonempty paragraphs and 9,891,257 words, including the alternative title analysis. Some distinct titles point at overlapping texts.
- The label *Billy Budd* gave **zero of 127** paragraph matches against the named edition. An alternate *Moby-Dick* edition recovered 120. [Audit](../results/volume_editions.csv). The primary full-source analysis excludes that label and requires successful alignment of all evidence. This leaves 1,861 requests in 19 books. The 19 labels have 1,890 requests before filtering. The [sensitivity table](../results/volume_connection_test.csv) also gives the corrected 20-label result, strict matches, and the all-request denominator with unmatched items counted as misses.
- Scores average equally over books. Paired 95% intervals resample books, keeping groups of overlapping titles together in the smaller panel. The follow-ups after the first retrieval results are exploratory. Some public texts could have influenced earlier source-only models. This is a test of the question and evidence split.

### The cost of the missing paragraph

Keep a single ranking and expose increasingly long prefixes. The [mixed topic reader](../CONNECTIONS.md) estimates repeated terms linking different passages, using lexical, pooled neural and token-level comparisons. [Measured full-book results](../results/volume_connection_test.csv) follow.

| Paragraphs shown | Mean words | At least one required | Mean fraction covered | All required |
|---:|---:|---:|---:|---:|
| 1 | 151 | 76.80% | 40.69% | 20.04% |
| 3 | 457 | 88.50% | 54.71% | 30.35% |
| 5 | 752 | 92.25% | 60.04% | 34.77% |
| 8 | 1,183 | 94.16% | 64.05% | 38.67% |
| 16 | 2,337 | 96.57% | 69.84% | 43.83% |
| 32 | 4,584 | 97.83% | 74.94% | 49.52% |

At eight paragraphs, complete recovery fell from **91.82% to 48.53%, 10.46% and 2.36%** as the required evidence increased from one to four paragraphs. The four-part questions still had at least one hit 94.53% of the time. When the evidence spanned at least 10,000 words, 16.38% of requests were complete. This is where a plausible-looking answer is especially unreliable.

Of four-part requests, only [6.95%](../results/volume_ceiling_test.csv) have all four passages anywhere in the initial mixed pool of 32. Even an oracle restricted to those candidates cannot exceed that value. Increasing the pool to 64 raises the bound to 14.18%, and 512 raises it to 66.76%. Spending more on the final solver while keeping a narrow proposal list leaves most of these questions impossible.

### Which parts of the design deserve credit?

At eight paragraphs the topic reader gained [13.41 points over BM25](../results/volume_connection_test_diff.csv) (+11.20 to +15.84), 3.49 over the raw hybrid (+2.43 to +4.61) and 0.97 over a trained version without topic features (+0.11 to +1.84). But misassigning the topic weights reduced the score by only 0.37 points (−0.40 to +1.12). The misplaced control even led by a small amount on validation. A training signal may improve generic ranking without recovering the intended relation.

An independent [diffusion comparison](../results/volume_prior_test_diff.csv) scored 38.73% at eight, 0.29 points above the local control (−0.23 to +0.82), 0.16 above one step and 0.10 above scrambled links. The main 38.67% becomes 39.48% with strict text matches, 38.54% using the corrected title and 36.20% counting every unmatched request as a miss. An apparent difference at the scale of a few tenths of a point can be smaller than an edition effect.

## 4. Give the reader an actual word budget

The first comparison displayed 1,183 words at eight passages for the topic reader versus 754 for BM25. Charge every word in every displayed paragraph. Open the longest whole prefix that fits. This keeps the earlier passages visible at later budgets and sometimes leaves room unused. The [preselected comparison](../READING_WORDS.md) uses 1,024 words with separate smaller and larger budgets.

A simple rule won validation among the original reading policies. Divide estimated relevance by the number of words. Keep the 32 candidate addresses fixed when comparing this rule with the same model in raw score order.

| Budget | Mean words shown | At least one required | All required |
|---:|---:|---:|---:|
| 128 | 59 | 47.02% | 14.94% |
| 256 | 183 | 73.52% | 25.18% |
| 512 | 436 | 85.37% | 33.29% |
| **1,024** | **950** | **92.59%** | **40.25%** |
| 2,048 | 1,963 | 95.50% | 45.51% |
| 4,096 | 3,609 | 97.37% | 48.28% |

[Word curves](../results/volume_limits_test.csv) · [Paired comparisons](../results/volume_limits_test_diff.csv) · [Same average words](../results/volume_limits_test_equal.csv)

- At 1,024 words the rule beat BM25 by 12.37 points (+10.76 to +14.05) and the raw hybrid by 4.59 (+3.03 to +6.13). **Reordering the same model alone improved complete recovery by 2.80 points** (+1.67 to +3.96).
- A direct length-adjusted marginal rule was just 0.05 points behind (−0.23 to +0.36). A favorable randomized mixture of fixed counts achieved 39.60% at the same mean words, only 0.65 points lower (−0.49 to +1.75). It can exceed the word cap on some individual requests. We cannot assign the total improvement to dynamic allocation.
- A 128-word opening is empty about a third of the time. Refusing to skip an earlier indivisible paragraph makes that a genuine limitation. The continuous interval reader can always open part of the chapter. Its different output contract no longer guarantees a full paragraph.

The [exchange argument in §81](../THEORY.md) explains when an exact order exists. Suppose a required set $H$ has probability proportional to $\gamma_{|H|}\prod_{i\in H}a_i$, and a reader reaches cost $c$ with probability $e^{-c/b}$. For adjacent candidates $i,j$ with earlier prefix $S$, the chances of completing the set with only $i$ and only $j$ next are each the same factor depending on $S$ times $a_i$ or $a_j$. Sets requiring both finish at the same time either way. Thus put $i$ first exactly when

$$
\frac{a_i}{e^{c_i/b}-1}\geq \frac{a_j}{e^{c_j/b}-1}.
$$

Repeated adjacent exchanges prove optimality within this model. As $c_i/b$ gets small, the denominator approaches $c_i/b$. The hypotheses explain why scoring per word is worth testing. They cannot establish that real readers have exponential patience or that marked evidence factorizes.

## 5. Treat connected evidence as a set

The pool study makes a different solution possible. Model complete groups of up to four passages among 32 candidates. There are 41,448 such nonempty groups. A question induces a probability for each group from predicted individual and pair scores. Optimize one order for four views at 1, 3, 5 and 8 passages. The predicted reward is the mean probability that the *entire* group has appeared. An efficient implementation sums subset weights, then uses dynamic programming. It can restrict the search to likely addresses while retaining an upper bound on competitors outside the restriction. See [the objective](../PACKAGE_ORDERS.md), [cost test](../PACKAGE_COST.md) and [proofs §§70, 71 and 75](../THEORY.md).

The selected joint order achieved [46.35% at eight](../results/hop_packages_test.csv) against 36.87% for BM25. A [wider ordinary topic ranking](../results/hop_depth_test.csv) achieved 47.45%. Even within the same trained ranking, increasing the candidate set from 32 to 64 raised accuracy by 0.32 points, with uncertainty including zero.

**What did the proof save?** Restrict permitted prediction loss to 0.01 on the four-view objective. Spend extra computation only when the current bound is too loose. On the 1,953 requests the [progressive calculation](../results/hop_matched_test.csv) took 1.79 s and met that tolerance every time, versus 7.20 s for a fixed 18-candidate search that failed to certify one case. The [paired ratio](../results/hop_matched_test_diff.csv) was 4.02× (3.90–4.10). Fixed 12 took 1.76 s with 33 unresolved cases. A different policy can be faster if accepting uncertainty is permissible.

A tighter counting bound resolved the last difficult cases without extending the 18-candidate limit. It needed the extra check on [two validation cases](../results/hop_count_val.csv) and [one test case](../results/hop_count_test.csv). The adaptive search averaged 1,647 subset states and 1.82 s in total. With the same stronger bound a fixed 14-candidate calculation also certified every test request in 2.12 s. Both calculations assume the candidate features are ready. Neither figure measures end-to-end inference or verifies the actual answer.

## 6. A field for unresolved parts of a question

A different model represents each question by 32 token matching channels and every candidate by its responses to them. Let $K$ be a positive matrix of passage responses, $r$ the prior over 192 candidates, $w$ the channel weights and $\lambda$ the cost of moving away from the prior. Choose passage weights $x$ on the probability simplex to maximize

$$
\sum_t w_t \log(K^\top x)_t-\lambda\,\mathrm{KL}(x\Vert r).
$$

A well-covered channel contributes less additional value. At equilibrium the channel demands $u$ and the passage distribution satisfy

$$
x_i(u)\propto r_i\exp((Ku)_i/\lambda),\qquad \dot u=w/(K^\top x(u))-u.
$$

This is a low-dimensional feedback equation, with componentwise division. The [solver](../FACETS.md) uses a dual optimization and measures the residual. Over [all 4,345 questions](../results/facet_construction.csv) it reached a gap at most $10^{-10}$ in at most 11 steps at the two tested temperatures.

The learned version reached [38.44% versus 38.06%](../results/facet_test_diff.csv) with comparable direct features, +0.38 points (−0.39 to +1.16). Equilibrium beat its first step by 2.36 points in isolation, but the prior by itself scored 34.38%, higher than the 33.72% equilibrium. At 32 paragraphs a permuted-channel control reached 50.65%, 1.13 points above the earlier ranking. This is a useful failure of the original interpretation. Richer inputs can matter even when the channel connections are scrambled.

### A precise sense in which more resolution helps

Require the same top *sets* as the full-precision solution simultaneously at 1, 3, 5 and 8. Give the solver a few bits of each response, including the range of its remaining uncertainty. A dual bound contains the unknown optimal distribution in a region defined by relative entropy. For a candidate set, the strongest competing set of a given exchange size removes its smallest weights and adds the largest outside weights. Checking those competitors against the region bounds the worst possible loss. Request more bits only when the bound cannot settle the decision. [Proofs §§82–84](../THEORY.md) · [Design](../RESPONSE_RESOLUTION.md)

| Task across all 1,953 test requests | Mean bits per response | Observed outcome |
|---|---:|---|
| Fixed 8 bits, exact sets | 8 | 40 disagreements with full precision |
| Fixed 12 bits, exact sets | 12 | 0 disagreements, 1,386 could be certified from the known ranges |
| Progressive, exact sets | **12.27** | 1,953 certified, 0 disagreements, nine full fallbacks |
| Progressive, allow 1% loss of model mass | **8.28** | 1,953 certified, 31 set changes, worst mass loss below 0.024 percentage points |

[Precision results](../results/facet_precision_test.csv). At the relaxed tolerance a fixed eight bits happened to pass empirically, but could only certify 1,423 cases. Revealing complete rows instead of bits needed 191.96 out of 192 rows. The most useful uncertainty information here concerned **every** passage a little.

The [timing experiment](../results/facet_timer_test.csv) modeled a reduction from 48.00 MB to 12.42 MB of responses at the relaxed tolerance. Local computation increased from 1.29 to 2.51 seconds. A link slower than about 233 Mbit/s could reverse that comparison under ideal bit packing and no extra communication delay. Full neural scores had already been generated. No network or reading speedup was measured. These guarantees concern the supplied mathematical objective and floating-point checks. They do not certify which four paragraphs a person needs.

## 7. Let a stronger model reread the shortlist

After the first results we added two released cross-encoders, [Ettin 32M](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1) and [Ettin 400M](https://huggingface.co/cross-encoder/ettin-reranker-400m-v1). Each can read a proposed paragraph together with the question. The experiment keeps the same 32 proposals and evaluates ranking with the new scores, with and without additional features. The smaller panel below uses the **evidence-paragraph pool**, including all 1,953 requests. The larger text collection appears separately. [Evaluation plan](../NOVEL_REVIEW.md).

| Ranker on the smaller panel | Complete at eight | Difference of selected reader over this ranker [95% interval] |
|---|---:|---:|
| BM25 | 36.87% | +12.59 [10.63, 14.78] |
| Local reader before new review | 46.12% | +3.34 [2.28, 4.35] |
| Earlier topic reader | 47.45% | +2.01 [0.86, 3.06] |
| Small review, all features | 47.23% | +2.23 [1.32, 2.99] |
| Large review, local features | **49.87%** | −0.41 [−1.22, +0.38] |
| Large review, all features, validation choice | 49.46% | — |
| Both reviews, all features | 49.46% | +0.00 [−0.53, +0.52] |

[Selection](../output/hop_review.json) · [Test scores](../results/hop_review_test.csv) · [Differences](../results/hop_review_test_diff.csv)

This is evidence that a better reader can improve ranking on the same passages. The additional features do not beat the matched large local reader. The chosen policy found *some* evidence for 98.89% of questions, but complete evidence for 98.45%, 70.00%, 23.55% and only **6.33%** when the gold answer required respectively one, two, three and four pieces. For four pieces the probability of finding at least one was 98.73%. Average top-eight cost was 1,188 words over all questions.

### One order can have incompatible best prefixes

Suppose opening a chapter card must preserve its earlier first source. The best single source under uncertainty may be absent from every acceptable two-source set. The [small counterexample](../THEORY.md) and [interactive reader](../output/Vectorai-Zoom.html) make this conflict explicit. Optimizing each view independently misses it.

For each of 32 items a cheap computation gives an interval $[l_i,h_i]$ for the expensive model's nonnegative mass. Choose one order and require the first 1, 3, 5 and 8 items to be within a tolerance of the best set at the same depth. Measure loss as missing model mass relative to **all** model mass. At every depth and for every rival set, the largest value of

$$
\text{mass(rival)}-\text{mass(prefix)}-\epsilon\,\text{mass(all)}
$$

uses upper endpoints on rival-only items and lower endpoints elsewhere. The worst rival removes the weakest included lower bounds and admits the strongest outside upper bounds, checking each possible exchange size. A simultaneous plan has to satisfy these tests at every required depth. [Section 78](../THEORY.md) proves the search and pruning rules. The [planner](../native/viewplan.cpp) uses integer arithmetic. The [reader](../src/checklist.py) checks more passages if the remaining uncertainty cannot yet support a single list. The mass objective does not use gold evidence.

| Validation choice | Tolerance | Expensive pairs per question | Pair tokens | Complete at eight | Mean evidence fraction over four levels |
|---|---:|---:|---:|---:|---:|
| Small, review all with the chosen comparator | — | 32 | 7,031 | 46.48% | 62.49% |
| Small, capped correction | 0% | 10.24 | 2,038 | 46.92% | 62.66% |
| Large, review all | — | 32 | 7,031 | 49.46% | 65.67% |
| Large, no cap | 1% | 30.29 | 6,657 | 49.29% | 64.59% |
| Both, review all | — | 32 + 32 small | 7,031 + 7,031 | 49.46% | 65.71% |
| Both, capped correction | 5% | 18.22 + 32 small | 3,763 + 7,031 | 48.58% | 64.33% |

Work here is averaged over **requests**. In the [paired differences](../results/hop_check_test_diff.csv) the work columns use **equal book weights**, giving 10.18 instead of 10.24 for the small plan. All three plans resolved every request. The small plan spent 29% of the full token cost and gave up no mass under its own capped score. Its gain against the selected unrestricted comparator was +0.44 points [−0.71, +1.57]. Its difference against a best fixed mixture at the same cost was −0.28 [−0.61, +0.09]. The large and combined plans lost 1.08 and 1.38 points of mean evidence fraction against unrestricted ranking. Both miss that part of the one-point criterion. A score cap changes what the guarantee is about.

[All settings](../results/hop_check_test.csv) · [Choice](../output/hop_check.json) · [Independent membership ledger](../results/hop_ledger_test.csv). In the membership ledger, the small model with a half-unit cap spent 29.83% of full token cost through the four views with zero mismatches. Removing the cap raised that to 76.38%. For the large model removing the cap raised 33.93% to 97.38%. The comparisons here charge only review work after the shortlist. They do not measure throughput.

**Retest with a word limit.** The selected combined capped order with marginal gains reached 29.80%, 40.99%, 48.91% and 56.34% complete at 256, 512, 1,024 and 2,048 words. At 1,024 it used 947 words on average and beat the earlier topic ranking by 2.45 points [0.88, 3.80]. Reordering the earlier topic scores themselves by marginal benefit erased the advantage (−0.04 points [−1.59, +1.35]). [Word results](../results/hop_limits_heavy_test.csv) · [Same caps](../results/hop_limits_heavy_test_diff.csv) · [Same average spend](../results/hop_limits_heavy_test_equal.csv). A stronger cross-encoder and a better way of spending the available words are separate interventions.

## 8. Buy the reviews that can complete an argument

A 32-passage pool with four required items has up to 35,960 candidate four-source sets. With eight possible reader replies per passage there are $8^{32}$ response vectors for a full review. Merely adding the expected gain of every singleton review can count the same benefit twice. A reader needs a way to compare groups of reviews cheaply.

### The probability model

Give candidate $i$ a positive weight $w_i$. Forecast a distribution over how many items the reader needs and how many might be available in the shortlist. At a fixed count, give each possible evidence set probability proportional to the product of its weights. Fit separate response distributions for irrelevant and relevant passages. A paid response updates a passage weight by its likelihood ratio. The model assumes different passages' replies are independent conditional on which passages are relevant. It allows dependence in the set of relevant addresses and in the unconditional distribution of the replies.

[Section 92](../THEORY.md) proves that a single ordering by the updated weights maximizes both the probability of finding all the sources and the fraction found, at every display depth under this model. A singleton review can help only if it can cross a display cutoff. [Section 93](../THEORY.md) integrates a whole group of possible reviews exactly with a small polynomial recurrence. It keeps track of how many items rank ahead of a possible reply and how many of them could be real evidence. The [code](../native/reread.cpp) and [independent tests](../tests/test_reread.py) cover repeated scores, missing evidence, zero probabilities and deliberately redundant reviews.

A concrete example explains why calibration matters. Suppose exactly one of two passages is correct, both initially equally likely. A check has sensitivity and specificity of 99% at each site. A single check raises the best expected accuracy from 50% to 99%. Two such checks still give 99%, as the gain on agreeing observations is offset by ties. Adding the two gains would predict an impossible 148%. Exact integration fixes that mathematical error. Real readers will benefit to the extent that the assumed distribution reflects real books.

### Use a queue of questions

Fit on 1,643 questions in 16 books. The 52,576 passage pairs include 3,154 marked positives. Use eight bins for each observed Ettin 400M score. Compare fitted likelihoods and simpler distributions. For each question, consider buying a prefix of 0, 1, 2, 4, 6, 8, 12, 16, 24 or 32 reviews in a specified order. Forecast the probability of completion at eight plus half the mean fractional coverage at 1, 3, 5 and 8. A separate [integer allocator](ADAPTIVE.md) shares a quarter of full review tokens across at most 32 consecutive requests. It has no access to the actual observations when scheduling.

The validation winner used a simple order within each question, decreasing predicted relevance variance per input token. It then used **joint group values** to distribute work across questions and the original continuous local model to read the observed scores. The more elaborate ordering by information gain and the discretized posterior were separate controls. [Plan](../REREAD.md) · [Frozen choices](../output/hop_reread_choice.json) · [Fit](../results/hop_reread_fit.csv)

| Test on evidence-paragraph pools | Cost share | No review | Complete at eight | Mean coverage across views | Four-source complete |
|---|---:|---:|---:|---:|---:|
| Original cheap reader | 0% | 100% | 47.02% | 62.33% | 5.04% |
| Simple uncertainty with additive budget | 24.99% | 0.82% | 48.31% | 63.95% | 5.30% |
| Gain order and discrete posterior | 24.99% | 9.88% | 48.22% | 63.88% | 5.29% |
| Gain order, continuous local scorer | 24.99% | 9.88% | 48.71% | 64.11% | 4.59% |
| **Validation winner at one quarter** | **24.98%** | **34.56%** | **48.95%** | **64.22%** | **5.38%** |
| Validation winner at one half | 49.97% | 12.19% | 49.66% | 64.56% | 5.75% |
| Full local scorer | 100% | 0% | 49.87% | 64.63% | 6.04% |
| Full scorer using relative features | 100% | 0% | 49.46% | 65.67% | 6.33% |

[1,953 questions, all choices](../results/hop_reread_test.csv) · [Per title](../results/hop_reread_test_books.csv) · [Paired uncertainty](../results/hop_reread_test_diff.csv)

At the primary price the winner used 9.83 of 32 reviews on average and **1,756 of 7,031 tokens**. Against matched full local review it lost 0.91 points of completion [−1.48, −0.42] and 0.41 points of coverage [−0.60, −0.24]. The point estimates pass both one-point criteria. The interval for completion does not. Against the full scorer using relative features, coverage fell by 1.45 points [−1.84, −1.03]. The local form makes it easy to consider only a few candidates, but gives up relative information on the other ones.

The best test-set static mixture for completion at this mean cost combined 11 and 13 reviews using the shared response distribution to order the candidates. The adaptive reader gained 0.22 points of completion [−0.43, +0.84] and 0.58 of partial coverage [+0.33, +0.83]. The combined objective difference was +0.51 [−0.16, +1.14]. Against the simple uncertainty rule the respective gains were 0.65 [−0.09, +1.33] and 0.27 [+0.08, +0.44]. Holding the more elaborate gain order constant, accounting for interactions instead of adding individual gains changed completion by just +0.04 points [−0.21, +0.33]. There is a mathematically real overlap problem. Its practical importance depends on the data. The [service protocol](../BOOK_SERVICE.md) measures the additional cost of implementing these choices.

## 9. Repeat the test on the full novels

The evidence-only pools hide the harder task of proposing a passage from an entire novel. We kept the same trained checkpoint families and trained new reading rules on the complete editions. We used the original top 32 hybrid proposals. A review has to be purchased even if the answer later comes from a different passage.

### Does paying for the large reader still help?

| Ranker | Complete at eight | Evidence fraction at eight | At least one | Mean words |
|---|---:|---:|---:|---:|
| BM25 | 25.26% | 46.42% | 75.55% | 754 |
| Cheap local reader | 38.42% | 63.98% | 93.96% | 1,158 |
| Mixed topic | 38.67% | 64.05% | 94.16% | 1,183 |
| Ettin 400M alone | 39.06% | 64.87% | 94.91% | 1,192 |
| Small review, all features | 39.14% | 64.83% | 95.11% | 1,147 |
| Large review, local features | 40.27% | 66.12% | 95.52% | 1,167 |
| Large review, all features | 40.67% | 66.58% | 95.82% | 1,165 |
| **Both reviews, development choice** | **40.37%** | **66.38%** | **96.06%** | **1,167** |

[Selection](../output/volume_review.json) · [Evaluation](../results/volume_review_test.csv) · [Paired uncertainty](../results/volume_review_test_diff.csv)

On the primary 1,861 requests in 19 books the selected combination gained 1.71 points of complete evidence [0.27, 2.95] versus mixed topic and 1.31 [0.71, 1.87] versus Ettin 400M alone. Relative to the large reviewer with the same auxiliary features it lost 0.30 [−0.82, +0.23 for the signed change]. The extra small review has little demonstrated value here. With the same denominator, one through four required sources gave 94.43%, 53.61%, 10.29% and **1.65%** completion. Among four-source questions at least one source appeared **94.88%** of the time. This is a particularly large gap between finding a plausible fact and supporting an entire answer.

**Change the budget from eight paragraphs to 1,024 words.** At an average 941 words the [selected rule](../output/volume_limits_heavy.json) reached 40.70% completion. The [unpriced order](../results/volume_limits_heavy_test.csv) reached 39.58% at 920 words, a difference of +1.12 points [0.63, 1.62]. A different rule with the large model alone reached 41.07%. The [strongest test-set static mixture at equal mean words](../results/volume_limits_heavy_test_equal.csv) reached 40.82%, a difference of −0.11 [−1.57, +1.36]. A cap and an equal average are different services. [Paired cap comparisons](../results/volume_limits_heavy_test_diff.csv).

### Pay for uncertainty or buy more information?

The [robust list policy](../output/volume_check.json) for the large model chose a bounded correction with 2.5% model-mass tolerance. Its **11.35 reviews and 2,180 tokens** on average gave 39.71% completion and 56.87% average coverage across four depths. All 1,861 mass checks passed. The direct bound used 11.50 and 2,207 at 39.87% completion. An equal-cost static mixture reached 39.82% [adaptive difference −0.66 to +0.39 points]. A simple gap rule used only 8.94 and 1,745 for 39.40%. [All policies](../results/volume_check_test.csv) · [Matched differences](../results/volume_check_test_diff.csv). Exact membership at the four depths with an unbounded large correction took 98.58% of full tokens under the [two-ended ledger](../results/volume_ledger_test.csv). There was little scope for cheap, exact stopping at that setting.

The [expected-value policy](../output/volume_reread_choice.json) instead shares a hard token quota. It considers the observed score distribution conditional on relevance and estimates how much a **group** of calls might matter. The selected rule at a quarter of full cost orders reviews near the boundary between ranks eight and nine, discounting long requests, then estimates joint gains across possible review depths. All 1,953 requests including the unmatched ones consume work. The quality column uses only the primary aligned population. Hence the full token denominator here differs from that in the preceding paragraph.

| Reading policy | Review token share | No review | Complete at eight | Coverage across levels | Four-source complete |
|---|---:|---:|---:|---:|---:|
| Cheap ranking only | 0% | 100% | 38.42% | 54.91% | 1.47% |
| Chosen at one eighth | 12.49% | 19.92% | 39.66% | 56.66% | 1.68% |
| Boundary heuristic and additive cost allocation | 24.99% | 0.05% | 39.48% | 55.82% | 1.83% |
| Separate gain ordering with local scoring | 24.99% | 8.60% | 39.79% | 57.29% | 1.83% |
| **Chosen at one quarter** | **24.99%** | **10.19%** | **40.07%** | **56.65%** | **2.54%** |
| Chosen at one half | 49.97% | 0.67% | 40.13% | 57.69% | 2.00% |
| Full local scoring | 100% | 0% | 40.27% | 57.83% | 1.65% |
| Full relative scoring | 100% | 0% | 40.67% | 58.83% | 1.65% |

[Requests and charges](../results/volume_reread_test.csv) · [Title-level outcomes](../results/volume_reread_test_books.csv) · [Differences](../results/volume_reread_test_diff.csv) · [Training counts](../results/volume_reread_fit.csv)

**One floor passed, one failed.** At a quarter budget the selected reader used an average 9.90 reviews, 1,455 of 5,823 full tokens. Completion changed by −0.20 points [−0.84, +0.41] from full local scoring. Partial coverage fell by 1.18 points [−1.39, −0.96]. The bounds are conditional on this split. Against the simple boundary heuristic it gained 0.59 points [−0.01, +1.25] on completion and 0.83 [0.62, 1.09] on coverage. Against a test-optimized static mixture maximizing completion, the corresponding differences were +0.25 [−0.08, +0.62] and +0.51 [0.31, 0.72]. Against the mixture maximizing the **combined** objective it gained just 0.38 points [−0.32, +1.04] on that objective and lost 0.35 on coverage.

**The bottleneck moved upstream.** For a question that needs evidence outside the proposed 32, no choice of calls inside that list can recover it. The [ordered question model](PATHS.md) broadens the candidate list to 512 and treats every part of the question as potential evidence. It produced clearer gains for partial coverage than for complete answers. The [next test](../FRAGMENTS.md) changes the unit of representation.

## 10. Timing the entire retrieval and review path

The first estimates used saved answers from every possible review. The [live comparison](../BOOK_SERVICE.md) recomputed the CPU front end and then issued real 400M model calls on Apple Silicon only for purchased passages. All methods paid the same per-title front end, including serialized intermediate records. The back end reopened each record, decided, scored and returned the source text. The sums describe a staged service. They exclude training and shared checkpoint startup. They are unsuitable as estimates of interactive latency for a single question. Each service charged 1,953 requests over 20 books in batches of at most 32. The candidate-pool task grades 1,953 questions. The full-edition task grades 1,861 aligned questions outside title 37.

| Input | Reviewer | Staged seconds | All sources found | Mean source coverage |
|---|---|---:|---:|---:|
| Supplied pool | No 400M review | 155.29 | 47.10% | 62.38% |
| | Six fixed | 565.24 | 47.70% | 62.97% |
| | Quarter, uncertainty | 846.93 | 48.65% | 64.21% |
| | Half, uncertainty | 1,484.88 | 49.40% | 64.58% |
| | All 32, local | 2,748.60 | 49.42% | 64.63% |
| | All 32, unrestricted | 2,749.47 | 49.22% | 65.53% |
| Whole books | No 400M review | 1,487.69 | 38.19% | 54.74% |
| | Nine fixed | 2,046.76 | 39.37% | 56.61% |
| | Quarter, boundary | 2,072.56 | 39.73% | 56.67% |
| | Half, fractional | 2,600.57 | 40.00% | 57.77% |
| | All 32, local | 3,657.90 | 39.97% | 57.89% |
| | All 32, unrestricted | 3,657.16 | 40.37% | 58.79% |

**The same kind of purchase has very different value on these two inputs.** On supplied pools the quarter policy reduced total time by a factor of **3.25** [3.23, 3.26] relative to full local review. Completion fell 0.77 points [0.31, 1.23] and coverage 0.42 [0.27, 0.60]. Both point losses fit a one-point allowance. Against six fixed it gained 0.95 points [0.03, 1.76] in completion and 1.24 [0.83, 1.64] in coverage, but took 282 more seconds. Unrestricted review increased the coverage deficit to 1.32 points.

Across the whole books the review stage alone sped up 3.71 times. The initial work now cost 1,487.26 seconds, versus just 154.87 seconds on supplied pools. The resulting total ratio was **1.76** [1.61, 1.95]. Completion lost 0.23 points [−0.33, 0.80]. Coverage lost 1.23 [1.00, 1.46]. Relative to unrestricted full review the deficits grew to 0.64 and 2.13. Nine fixed reviews took slightly less time and their completion deficit of 0.36 points was inconclusive. Paired intervals resample titles with overlapping editions grouped. The [shorter evidence views](FRAGMENTS.md), [1,024-word service](BIDS.md) and [static library lookup](COINCIDENCE.md) tackle different parts of these costs.

[Supplied-pool totals](../results/hop_reread_live_test.csv) · [Paired contrasts](../results/hop_reread_live_test_diff.csv) · [Whole-book totals](../results/volume_reread_live_test.csv) · [Paired contrasts](../results/volume_reread_live_test_diff.csv)
