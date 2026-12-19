# Vectorai research results and open questions

[Read the research checkpoint](DECISION.md) · [Five design questions](DESIGN.md) · Updated 18 December 2026

[Latest results and what changed](LATEST.md) · [Acceptance tests](GOALS-UPDATE.md) · [Remaining work](GAPS.md)

**The useful discovery is where to spend the next read.** On familiar questions a small model can select enough evidence to approach a much more expensive reader. Compiling a book also makes changing an existing view extremely cheap. A separate, much harder problem is deciding what the book must retain for a question that has never been asked. We have no general result that an AI-generated picture of a vector field preserves this information or beats a direct computation.

[Try the reader offline](output/Vectorai-Zoom.html) · [Explore a learned field](output/Vectorai-Field.html) · [Try your own sentence](output/Vectorai-Quotations.html) · [Test all sixteen views](output/Vectorai-Passages.html) · [Short PDF](output/pdf/Vectorai-Checkpoint.pdf) · [Full research PDF](output/pdf/Vectorai-Research.pdf) · [Study guide](README.md) · [Criteria set before testing](PROTOCOL.md) · [Scientific comparisons](RESEARCH.md) · [Proofs](THEORY.md)

## What we built

1. **A book memory.** Keep reversible text and source coordinates. Learn where evidence might be, how items relate and when each should enter a view. The [four-book demonstration](output/Vectorai-Zoom.html) lets you locate the exchange about wine in *Alice* and expand a short answer into its surrounding context. This changes a view of stored information. Different questions can still require different model work.
2. **An equation with a reading interpretation.** In one version each word and link has a predicted credit rate for the reader's current purpose. Integrate the rates and assign release times under word and dependency constraints. In another version, estimates of which passage could change an answer determine where to spend more computation. We tested [actual attention features](README.md#1--what-is-actually-encoded), learned fields, analytic solutions, and direct controls given the same inputs.
3. **A way to challenge the output.** Ask what exhaustive scoring would select, what independent references say and what the service actually costs. A proof of agreement with the expensive model covers only the first question. The [audit](WITNESS.md) samples a fixed queue of questions, finishes those sampled and uses their results to decide how far the rest should be read.

## Can we preserve an entire quotation at different levels of detail?

On [60 evaluation books](evidence/GUTEN.md) the complete supporting phrase appeared in **675, 957 and 1,126 of 1,800** answers at 48, 112 and 224 words. Every previous word stayed visible. The average improvement over the best fixed focus selected on validation was 1.35 points [0.57, 2.15]. There were 299 questions without an exact match anywhere in their supplied book. A 16-word sampling grid missed 146 recoverable phrases found on a one-word grid and found 43 that the finer grid missed. The model's predicted value improved monotonically. Real evidence recovery did not.

On [all 3,000 questions](evidence/GUTEN-RETRIEVAL.md), the first passage contained the marked phrase 66.70% of the time. Adding the local field to four search signals raised recall from 58.00% to 61.33%. The additional gain came from neural models. Once a reader has the predictions, checking only change points reproduced all 709,551,270 densely scanned starts' optimal choices in 87.47 ms versus 3.573 seconds. Preparing predictions still dominates.

[Adaptive inspection](evidence/GUTEN-INSPECTION.md) reproduced every bounded address and score using 17.83% of the neural input on fixed predictions. Even perfect foreknowledge of what the calls would reveal required 17.72% for that guarantee. In the [live test](evidence/GUTEN-LIVE.md) eight delivered answers shifted because of numerical differences, with no change in evidence recovery. The adaptive reader served all 1,800 requests in 61.06 seconds versus 227.01 for the exhaustive model and 65.95 for the fastest qualifying fixed reader. The goal against both failed.

On those same books, [several charged excerpts](evidence/BIND.md) recovered 74 more phrases than one continuous excerpt across 5,400 views. A direct policy beginning with the largest allowance then reducing it by stages found 17 more than the field. The [scale study](evidence/BIND-SCALE.md) solved all reading prices for one million possible phrases on synthetic coordinates up to two trillion. This measures the cost of the display rule. It leaves ranking, source retention and language understanding open.

A [stricter test of the opportunity to save work](evidence/VETO.md) lets unobserved model scores vary as long as every displayed word stays the same. It saved 3.59% of the earlier adaptive input. Even a selector that knew every reply would still need 95.47% to prove identical positions. Allowing two thirds of the predicted credit on every request saved 38.48%, with 45 fewer phrases across 5,400 views. No rule halved input at a cost of at most one percentage point.

A [different prediction for unread regions](evidence/DEFER.md) more than halved input on the same books. The selected policy spent 698,283 tokens, recovered 2,713 complete phrases and needed 7,477 of 57,600 detailed phrase predictions. The input ratio was 2.31× against the earlier adaptive rule and 1.61× against the qualifying fixed four. The net evidence change of −0.43 points had an interval of [−1.09, +0.19]. The two-round alternative found 2,725 with 735,660 tokens. All 64,800 decisions agreed with full computation of their respective mixed forecasts.

[Mixing 65 fixed readers](evidence/DEFER-PRICES.md) shows why the equality condition matters. At a bill of 735,660 tokens the two-round reader gained 1.56 points [0.92, 1.95] over the best fixed mix. For exactly 2,725 hits that mix would need 2.64× as many tokens. The mix needed only 1.50× for our one-point target. The less conservative adaptive rule cost 501,863 tokens but fell 11 hits short of eligibility.

[Delivering those excerpts live](evidence/DEFER-LIVE.md) changed the ordering. Two rounds took **27.82 seconds** and retained 2,725 complete phrases. The chosen rule, which asked again after every observation, took 29.38 seconds and lost four hits relative to its earlier simulation. Two rounds were 7.96× as fast as the exhaustive reader, 1.98× as fast as our previous adaptive reader and **1.26× [1.06, 1.64]** as fast as the quickest qualifying fixed reader. Including the same book preparation brings the last ratio to 1.002×. The 2× challenge remains open.

[Removing contextual embeddings](evidence/SPARSE.md) made the initial search less accurate. The earlier pair field added 2.78 points to two BM25 signals, but adding all higher-order interactions did no better than counting nearby words. The new solver reproduced **25,938,000** peak values and locations in 0.99 seconds versus 11.98 by scanning words. [No sparse system](evidence/SPARSE-VIEWS.md) reached the required 2,682 complete phrases. The chosen rule produced 2,552, with a maximum of 2,613 across all 195 settings measured. The [local computation](evidence/SPARSE-PATHS.md) reproduced every display and score across 59,400 possible reading choices. It needed more distinct forecasts than caching the previous computation.

[Fresh delivery after accelerated preparation](evidence/SPARSE-LIVE.md) took **28.08 seconds** for the two-round reader, 34.99 for four reads and 182.84 for all 32 with delayed expansion. Two rounds delivered 2,728 complete matches versus 2,685 and 2,736. With a freshly prepared book the advantage over four reads was only 1.014×. The shared writer is better on this device. The word-only alternative misses on quality and the remaining work still falls short of a twofold saving.

[Storing which breaks follow each word](evidence/PUNCT.md) instead of all candidate pairs reduced the quotation library from 314.41 MB to 2.22 MB across the 60 books. With the original text, word positions, dictionary and vectors the total fell from 582.86 to 270.67 MB. All 45,422,994 possible quotations across 100 books had identical boundaries. Recreating the requested intervals cost an extra 47.5 ms across the 1,800 questions.

A [fixed word table and a differential equation](evidence/RADIAL.md) let us score every position at three scales. Moving the question projection before the integration preserved all passage and region ranks over 100 books. For the static region vectors alone, 116.68 MB of IDs and norms replaced 1,482.89 MB of 64-bit vectors. Three decays beat three comparable flat windows by 15 first hits on 1,800 questions, with an interval crossing zero. The [chosen adaptive reader](evidence/RADIAL-VIEWS.md) scored 2,661, just 21 below the floor, but cost 1,597,205 joint input tokens. None of the 156 new policies passed.

[One pass with Bekko](evidence/POOL.md) kept the first result competitive with the earlier two-pass writer. The position field increased first-hit recall from 60.67% to 62.89%. Using the new reader on all 32 candidates found 2,749 complete phrases. [Choosing how much to read](evidence/POOL-VIEWS.md) reduced neural inputs from 9.01 million to 679,227 with 2,717 successes. The cheapest fixed three-read policy meeting the original 2,682 floor needed 839,384. A random mixture needed just 711,618 in expectation. The adaptive gain over that mixture was only 1.05×. The stronger quality criterion also failed under resampling.

In the [30-service comparison](evidence/POOL-LIVE.md), the first 30 questions per book cost 125.47 seconds across 60 books with one-pass Bekko versus 501.88 with the previous two-round BGE service. This is a **4.00× saving in elapsed time** at 11 fewer complete matches. With the new book already prepared, adaptive reading took 27.73 seconds versus 28.33 for three fixed reads, **1.02×**, gaining 33 matches. The primary method did not prove a loss within one percentage point of exhaustive reading. A faster [CPU implementation](evidence/SPRUCE.md) cut search and display time on saved replies from 10.36 to 2.57 seconds across all 1,800 questions, matching every prediction. Both fixed and adaptive readers can use this improvement.

## Did a finer field change the meaning of the answer?

For [57,600 region choices](evidence/GROVE.md) a single correction chose the same best cell as half precision 84.42% of the time. Four corrections reached **96.01%**. Proving every choice took 385.79 MB, versus 353.89 MB for the direct scan. With [the same decoder](evidence/GROVE-VIEWS.md) and no additional neural reads, splitting a region into 1, 2, 4 or 8 cells gave **2,343, 2,356, 2,370 and 2,368** complete quotations in 5,400 excerpts. With all 32 reads, a single correction and full precision differed by just four successes. The policy selected for the single correction fell 48 below the required 2,682. The additional information helped reconstruct vectors much more clearly than it helped choose what to read.

[One lossless description per cell](evidence/WILLOW.md) allows the reader to fetch only the additional bits required. It found exactly the same 57,600 winners while inspecting **110.75 MB instead of 353.89 MB**, a 3.20× ratio. Complete bank storage fell only from 579.32 to 529.72 MB. The vectorized direct scan took 31 milliseconds, the selective computation 359. This solved a data access problem for the field. The reader still needs to demonstrate that the winning cells help it choose better quotations.

## Where did the faster reader spend its time?

[A twelve-service test with fresh neural calls](evidence/SPRUCE-LIVE.md) put the two-round reader at **18.70 seconds**, down from 26.48 for identical evidence. It found 2,713 complete phrases versus 2,684 for the fastest qualifying fixed reader in 20.33 seconds. This is a 1.42× software gain and a 1.09× adaptive gain. The neural calls take 15.97 seconds. Even free search would fall short of doubling speed against the three-read control.

[Smaller answer models](evidence/BIRCH.md) failed to reach the original 2,682 requirement. The strongest setting chosen on validation found 2,651 complete phrases. At equal depth and work it beat the eight-layer student trained only on endpoints by 40 and trailed the twelve-layer teacher by 84. On [repeating the teacher](evidence/BIRCH-CROSS.md), changing only the saved neural replies had zero effect on match labels across all 36 schedules on both splits. Changing the fitted scoring functions alone moved 352 displays for the original adaptive rule and cost eleven matches overall, enough to affect close comparisons.

## Did a smaller neural model or a better decision save more work?

The [comparison of 60 live services](evidence/BIRCH-LIVE.md) timed new requests on the same prepared books. The eight-layer model shortened 9,040 reads from 31.35 to 23.69 seconds. It had 2,651 complete quotations against the matched teacher’s 2,735. The previous two-round service found 2,713 in 18.85 seconds. None of the twelve smaller models reached the quality floor. Three fixed reads reached 2,679 with refitted scoring models. With the earlier fit, the same count had already reached 2,684, enough to qualify. Keep that earlier comparison.

The [new two-round decision](evidence/CEDAR.md) used 613,992 input tokens, 15.5% fewer than the earlier two-round replay, with 2,701 hits instead of 2,713. The value of purposeful allocation was 71.5 extra hits [37.1, 107.1] over an exact within-book permutation expectation. Against a mixture of the same model’s fixed budgets at the same token cost, it gained 1.03 points [0.40, 1.58]. Against 1,418 fixed alternatives priced by neural arithmetic that fell to 0.46 point [−0.60, 0.99]. The planner could skip every read but never chose to under the selected settings.

Resolving more possible observations increased the budget from 1,096 reads at one bin to 3,952 at eight and 3,971 at 128. Hits rose from 2,457 to 2,701 and 2,703. The earlier convergence guarantee cost the main planner more than a full scan. With one-step lookahead it cut events by 19.88× at identical decisions. Neither figure measures the full cost of issuing and serving new requests.

## Did a larger field become cheaper and more useful?

[Integrating the probability that a reply beats a threshold](evidence/ALDER.md) made the 128-bin planner 9.84× faster than an exact merge, saving 54 milliseconds. At 4,096 bins the ratio was 228×. At eight the simpler method won. The four planners agreed with sorted enumeration on all 51,402 finite decisions after 97 exact fallbacks. For the main two-round reader, increasing from eight to 128 bins added two complete phrases. Neither 4,096 bins nor a continuous observation model changed the purchases again.

We separately [estimated the value of a read from its observed effects](evidence/LARCH.md). Only 258 of 5,760 training transitions changed the complete-phrase count. Balancing the heat kernel corrected drift in mean predicted reward to within $10^{-13}$ for forced continuation on the training records. The chosen policy gave every question seven reads. On the 60 books it found 2,746 complete phrases, 45 more than the earlier score planner, with 3.21 times as many joint input tokens. A fixed seven-read service could buy the same information in one round.

## Did the cheap article reader transfer to a different source?

On [31 other articles](evidence/ELM.md) we kept the complete article available and asked which positions of a new question still needed to change after layer 24. Attention over four layers selected twelve positions and got **387 of 509** decisions right. The corresponding differential score got **382**. It fixed five and spoiled ten relative to attention. Its net effect was −0.98 points [−2.40, +0.40]. An earlier vote that beat the full model on a different group lost ten answers here.

The full model got 395 correct in 580.32 seconds including preparation. A forecast of the change to the answer at layer 28 got 391 in 449.05 seconds. Both got 130 of 190 difficult questions right. The forecast met the observed targets, but uncertainty allows a loss greater than one point. The differential selector took 433.24 seconds and missed the thresholds by eight answers overall and three difficult answers. Even ignoring quality, unlimited reuse at these rates would improve its ratio against the full model only to 1.43×.

## What did the reading plan save on the clock?

The [30-service test](evidence/CEDAR-LIVE.md) measured **2,701 complete quotations in 16.54 seconds** for the selected two-round planner, versus 2,684 in 20.29 seconds for the fastest qualifying fixed count. That is a 1.23× speedup. At an equal expected cost, the best fixed mixture would give 2,652 matches. The planner’s gain was +0.91 points [0.32, 1.42]. It met the original quality floor on these books but only in 7,115 of 10,000 resamples. The corresponding 2× challenge remains open.

Changing the numerical resolution from eight bins to 128 bought eighteen more observations, moved seven excerpts and gained two complete quotations. Further changes to 4,096 or a continuous calculation preserved every answer. The neural calls took 13.80 seconds, above the 10.14 seconds available to the whole service for a twofold gain against three fixed reads.

## Does a better distribution of zoom paths improve the summary?

[Across 1,647 papers](evidence/HICKORY.md), the design reduced the worst leverage divided by rank to at most 1.030. The training law can be computed without enumerating every compatible sequence of excerpts. This gives a certificate for how well the training distribution covers **possible** score errors. It gives no guarantee of better language.

On 1,044 evaluation papers, the joint model scored 32.63 mean ROUGE-L compared with 32.71 for an independent loss and 32.72 for the previous projection. All five simultaneous intervals contained zero. Replacing the design with uniform probabilities at fixed settings changed the output on 611 papers and moved the mean by only 0.0008. The primary preserved all prior words. Allowing it to replace words improved the mean by 0.45 points but caused 979 papers to lose earlier evidence. The best feasible answer with the reference key scored 36.73. Most of the remaining gap is in predicting good excerpts.

## Can we plan every work allowance at once?

For known additive word scores and a fixed number of layer groups, [the exact planner](evidence/OAK.md) computed the optimum for all integer allowances in sorting time. On 4,096 positions with two groups the calculation was 172× as fast as dynamic programming. It matched an independent calculation on all 148,230 tested allowances. On 8,388,608 artificial positions it produced 16,777,217 optimum values in 1.10 seconds. This timing excludes estimating a word's value, recovering individual schedules and doing the chosen work. Requiring every schedule to include the previous one can make exact optimization impossible.

## Can retrieval and local scoring run faster?

[Across 2,048 tuning questions](evidence/FIR.md), distributing independent neighborhood calculations cut preparation from 3.19 to 2.54 seconds. All 13,641,213 values agreed with serial preparation on all three runs. An overlapping alternative took only 1.89 seconds but changed 1,365 gates, making it ineligible. This cost ends before the reader chooses and verifies passages.

## When is a derivative a better guide than attention?

[The whole-reader derivative](evidence/ROWAN.md) kept the same span for 1,639 of 2,048 pairs at half passage length. The matched attention mixture kept 1,505. The paired gain was 6.54 points [4.47, 8.76]. Both included the original answer endpoints every time. The difference came entirely from context. A simple window around the teacher's answer was stronger at 1,709. All three saw the full prediction first. The derivative was accurate at a small suppression of 0.02 log units but worse than predicting zero change at 8. We used 74,546 additional pairs to provide supervision for predicting the fields without the complete teacher at decision time.

## Can we improve coverage on increasingly deep graphs?

[At 2,048 levels](evidence/JUNIPER.md) and 16 attempts, the ordinary method achieved a worst leverage of 3.329 times rank. Exponential updating reached 1.011. The [corrected extrapolation](evidence/REDWOOD.md) did better at 1.007, reversing the earlier result on all four deep cases. Shifting each transition by its own mean eliminated 69 numerical rejections across the fourteen test graphs. This calculation covers possible paths. It does not improve the words by itself.

## Did restoring the original numerical grouping fix the problem?

[The second implementation](evidence/CYPRESS.md) waits for exactly 4,096 question wordpieces before projecting each full block, even while the search processes whole questions. All 18 output arrays matched across 41 runs. On a second collection of 2,053 requests the median preparation time was 2.006 seconds, versus 3.329 serial and 2.672 for the previously accepted parallel schedule. The gain applies to every reader using the same front end.

## Can the reader anticipate the context of a new question?

[A small second model](evidence/MAPLE.md) used the question and a prepared index to predict where the full reader would be sensitive. At half length, blending this estimate with likely answer locations reproduced 1,544 of 2,048 original answer spans. Blending attention with the same locations reproduced 1,482, a difference of 3.03 points [1.44, 4.76]. Influence alone reproduced 1,557. This is a controlled comparison with the paragraph supplied in advance. Of the 504 disagreements for the proposed mixture, 474 occurred with both original endpoints still present.

## What exactly changes when we store an extra relation?

[The word-count calculation](evidence/WALNUT.md) distinguishes a probability law over answers to one question from the original book. A field recording individual occurrences by length answers every expected word F1 request exactly. It can forget which nouns go with which adjectives. For intersection over union, at up to 30 words and a vocabulary of at least 60, the best possible worst-case error was 8.579 points at order one, 1.472 with pairs and 0.253 with triples. The proof constructs two indistinguishable records that limit every decoder at each order. All 305 equal-length and 1,206 unequal-length certificates were checked with rational numbers.

## Does the compression survive when answers must be quotations?

[The real passage calculation](evidence/ACORN.md) counted 8,233,356 intervals. At 30 wordpieces, allowing only nonempty normalized answers left 5,036,219 free probabilities after merging identical word bags. An exact record for every expected F1 request needed 4,212,074, a factor of 1.20. One of 2,020 passages reached 2×. Two endpoint scores per position used 607,470 numbers but cover a smaller family of distributions.

## Does preserving context help against human answers?

[The quarter-budget reader](evidence/PINE.md) reached 85.52 answer F1 on 1,024 questions with two possible passages. It beat matched attention by 3.70 points [2.44, 5.09] and the best contiguous window by 4.61 [2.74, 6.41]. Taking out the heat step changed F1 by −0.38 points with an interval spanning zero. At 42.26% of full padded position–layers the primary reader still lost 3.68 points to full access. At half budget the observed loss was just 0.53, but padded work rose to 68.85% and the one-point loss limit remained uncertain.

## When can the best quotation be certified early?

[The stopping theorem](evidence/OLIVE.md) uses the probability of one answer and the length distribution of its competitors. For a one-word proposal with only 30-word alternatives, more than 50.82% is enough for the best expected word F1. With only the maximum length 30, the sharp common cutoff is 79.19%. Exact enumeration agreed on 6,524 synthetic laws. This certifies a decision under the model, with the time and accuracy on real questions still to be measured.

## Does predicting the missing words rescue a cheaper verification?

[The recorded replies](evidence/YEW.md) let us test 795 policies on one development queue and compare the selected ones on another. [An adaptive purchase](evidence/PEAR.md) used 65.37% of the original neural work. Answer F1 was 83.90, below the 85.15 floor. The paragraph and both difficult-group targets passed. With a quarter of passage work and all eight candidate passages read, [extending the scores](evidence/ASH.md) by heat flow improved answer F1 by 0.011 points [−0.081, 0.098]. Most differences from the original reader occurred even with both endpoints available.

## Does a more accurate probability field improve quotation choice?

[The word rule](evidence/PLUM.md) improved answer F1 by 0.21 points on the short reader [−0.05, 0.45]. At the chosen temperatures all 10,240 decisions were identical at 4,096 and 33.6 million probability units. The length proof avoided 9,098 final maximizations. Decoding took 700 milliseconds versus 875 prepared. Computing the occurrence tables took another 41.8 seconds and the original endpoint maximum needed just 215 milliseconds.

## Is the highest probability enough?

[The overlap proof](evidence/LIME.md) explains why simply choosing the most probable words can fail. The best expected word F1 bag had zero probability in 63 of 13,063 small constructed cases. A record of how many proposed words occur at each possible length can establish the winner without storing the others. All four worst-case constructions attained their predicted bounds.

## What did a sharper proof and a smaller word index buy?

[The compact calculation](evidence/BEECH.md) recovered all 8,233,356 normalized source phrases. Preparing the additional index took 0.512 seconds versus 41.81 previously. Exact selection took 151 milliseconds versus 700 for the previous method and 770 for full enumeration with the new index. The extension using overlap counts avoided another 808 complete decisions over using lengths alone. The simpler compiled endpoint method took 28 milliseconds. These comparisons begin with the neural scores available.

[The best local weight for stored context](evidence/CHESTNUT.md) depends on how much the scores and values might move. In 881 of 1,200 simulated cases the worst-case rule put more weight on the stored group. With both groups initially receiving half the weight and stored scores moving by factors of ¼ to four, the robust weight rises from 0.556 to 0.8 as the possible value error grows. The error model applies to one fixed query and layer. We have yet to show a gain in human answer quality from those weights.

[Restoring the context of skipped words](evidence/ASPEN.md) with a 5.60 GB passage cache lifted the original quarter reader from 79.71 to 81.95 F1. The adapted reader reached 85.52 with no such cache. Using the true joint model's messages instead reproduced 20,473 of 20,480 restricted endpoint choices across two readers and five layouts. It needed the original full pass. No reusable candidate met both the quality and arithmetic conditions.

[Letting a word send one last key and value](evidence/POPLAR.md) raised the adapted quarter reader from 85.52 to 86.91, +1.39 points [0.51, 2.32], on 1,024 questions with a source and rival supplied. The seven-sixteenths variant scored 88.44 against the original full reader's 89.20 and used 48.53% of its estimated arithmetic. Padding raised that fraction to 61.72%. The F1 interval against full reading was [−2.03, +0.68], too wide for a one-point assurance.

[Training on complete legal phrases](evidence/LAUREL.md) got 86.56 F1 at a quarter of passage work against 86.44 for equally long training and 86.91 for the starting model. Neither difference passed the test. The additional epoch cost about eight minutes for each approach.

[Sorting by the surviving widths and exchanging rows](evidence/SEQUOIA.md) took the same seven-sixteenths reader from 61.72% to 50.11% of matching full arithmetic. Using compact dense rows brought the fraction to 48.62%, or 48.86% against an ideal full reader. This adds an intermediate permutation that has to move data.

[The optimal rectangular grouping](evidence/TEAK.md) for the second development group lies between 49.9720% and 49.9845% of full reading for groups of 32 at width alignment eight. All 512 groups and 1,749 multipliers passed independent checks. The saving relative to simple grouping is too small to pay for a costly online search.

[The measured reader](evidence/HEMLOCK.md) delivered addresses for 1,024 questions in 4.16 seconds, 1.67× faster than the original full reader at 6.95 seconds. F1 was 88.42 against 89.20, or 89.85 with the full adapted reader. It needs two supplied passages and precomputed features for the selector. Regrouping changed one returned answer.

## How much can better selection recover?

Even perfect access can show all four marked paragraphs on only **0, 0 and 16 of 509** requests at the three requested widths. At 4,096 words, 495 could fit and the best earlier priced method showed 71. A single retaining path reached all independent coverage limits on every request under perfect selection. [Full diagnosis](evidence/DAHLIA.md).

[Book retrieval at 4,096 tokens](evidence/WISTERIA.md) gained 0.40 points [0.10, 0.73] when adding the field to four other signals. On unchanged contexts, editing the reference alone caused literal hits to fail. [Visibility interpolation](evidence/JASMINE.md) needs just 17 samples for one specific millionth-scale tolerance, with a matching lower bound. None of these diagnostics certifies correctness of the final answer.

## How much did better quotation forecasts buy us?

[Differentiating a relevance model](evidence/AZALEA.md) and fitting new interval probabilities improved complete protected quotations from 671, 995 and 1,172 to 700, 1,024 and 1,211 on 1,800 requests per width. The matched fit without the new slopes gave 700, 1,021 and 1,212. The best direct choices reached 702, 1,045 and 1,224. The best controls allowed the same new signals and reached 714, 1,045 and 1,224. No gain on the first goal. The solver certified 1,796 of 1,800 path optima under the chosen forecast.

[Diagnosing the screens](evidence/CAMELLIA.md), 376 of 485 affordable short misses showed none of the reference positions. At most five words were missing in only 22. Protection reduced screens dropping a detected cue from a touched sentence from 528, 666 and 713 to zero. A later correction or an implicit denial can still escape the test. Only 14 of 1,800 complete answers can be extracted literally from their corresponding book. Measure answers and supporting quotations separately.

## Which differences can be proved without knowing the precise source span?

With perfect containment answers on every two-word cell interval, [the average difference](evidence/ANEMONE.md) between two existing readers is exact for 1,645 requests out of 1,800. The other 155 allow anything from 127 net losses to 49 net wins overall. [Checking only passages that can matter](evidence/ASTER.md) took 7,591 ideal bits in longest-first order against 18,488 for the shortest fixed list that always suffices. A different order read fewer words. Neither number measures inference time.

## Which recent improvements survived stronger comparisons?

- [Integrated question likelihood](evidence/MAGNOLIA.md) recovered 696, 1,047 and 1,234 complete phrases on the 1,800-question book panel. The best of 80 nested protected direct displays at each width had 702, 1,054 and 1,224. No interval with a positive lower bound at every width. A tangent measurement alone beat the matched integral by four hits overall.
- [Moving the word “not”](evidence/HYACINTH.md) left every yes/no answer of the small reader unchanged. Assigning the two actors to opposite roles repaired 216/216 pairs, as did a direct contrast using one polar question per actor. Neither applies to the 7,240 independently written CondaQA test items under the frozen grammar.
- [Predicting the utility of prior replies](evidence/LILY.md) improved on taking the latest reply by 3.13 F1 points on searched passages and 0.79 on supplied passages. A simpler direct mixture outscored it on both. Keeping a stable answer by paying a large penalty to change it reduced mean accuracy.
- [Planning each new ideal check](evidence/VIOLET.md) lowered the count from 6,922 to 6,177 on the comparison with the direct leaders. Even the unrestricted minimum of 3,616 single-interval questions is larger than half the new direct cost. Planning took more CPU time. These observations concern verification, separate from expensive model reads.

## Which discoveries still hold when we change the task?

**Combining checks helps.** [CROCUS](evidence/CROCUS.md) reduced calls but used too many words. [ZINNIA](evidence/ZINNIA.md) checked common and disputed excerpts and needed 3,383 ideal calls compared with 3,476 for its best new alternative. The estimated word-only saving has an interval that includes zero. The exact lower bound now precludes halving any of the three charges against those controls.

**The controlled negation repair does not apply to open language on this panel.** [LILAC](evidence/LILAC.md) fell back on all 7,240 CondaQA questions. With the full passage the forced-choice reader answered only 82 of 1,402 complete four-way groups correctly.

## Does a more accurate field select better passages?

[Projection of overlapping observations](evidence/GARDENIA.md) reduced cumulative error on all 1,800 questions. Under the same nested display rule the new reader recovered only five more complete phrases than the matched direct choice across 5,400 views. Against the 751-way comparison it lost 50. Additional reading alone cost about 45 minutes under concurrent load.

## Can we trust the differences between adjacent readings?

[The numerical study](evidence/PETAL.md) found two altered decisions in 258 prompts despite a correct causal mask. Giving each shared history a single owner and restoring native key positions reproduced every tested score. This made a separate sampling failure visible. Reading every eight words plus sentence ends missed 58% of relevance variation on two fitting questions. The relationship of those changes to usable answers remains open.

## What must change to halve cost?

[Reconstructing 30,000 initial replies](evidence/RUE.md) put the cheap answer at 69.28 F1, with 17.15 on the 480 low-locator cases. Keeping all other work and the observed mean price leaves room for 2,450 full reads. Even perfect corrections need at least 4,558. The counts hold for the stated menu. The payment in seconds depends on implementation.

## Does the direction of confidence help select the next sentence?

[ORCHID](evidence/ORCHID.md) asked three questions of each of 3,786 manuscript prefixes. It used the derivative from a four-billion-parameter model to estimate changes in preference as the reader could see more or less of each proposed excerpt. The selected nested reader scored 32.716 against 33.202 from 55 direct choices, a difference of −0.486 points (−0.722 to −0.421) over 1,044 primary papers. It lost at each width on both other panels as well. Despite preserving all earlier positions it omitted 220 wider markers in 173 of 6,417 views.

## Is a larger passage enough for a better answer?

[The same 1,800 questions at three widths](evidence/FREESIA.md) recovered 696, 1,047 and 1,234 complete phrases. Answer F1 was 15.16, 15.20 and 14.90. All earlier words survived, but answers got worse at least once on 625 questions. The answer worsened on 102 of the 538 steps where the quotation first became complete. The mean advantage over a blank input was +5.61 points (+4.19 to +7.04). The gap to the best of 181 earlier comparisons was −0.343 (−0.701 to −0.243).

[Checking all the available paths](evidence/PEONY.md) gave a nested answer-key ceiling of 23.47 F1 against 15.09 observed. Abandoning nesting raised the ceiling by just another 0.90 points. Even the answer key could reach exact normalized answers for only five, six and five questions at the three allowances. The count is specific to one model and the available screen texts.

## Are the better book answers evidence of better understanding?

The [joint selector](evidence/POPPY.md) raised 15.09 to 18.82 F1 against the earlier fixed method but lost 60 complete supporting phrases across 5,400 views. A direct selector with the same observations could do better. [Matching the three selected reply lengths](evidence/THYME.md) on every question left just 0.10 F1 of mean advantage over a uniform legal alternative. The [edit-trained small reader](evidence/BLUEBELL.md) kept 972 of 1,107 answers it needed to change when the full passage was visible.

A [lower bound on measurements](evidence/VERBENA.md) rules out halving the 84,414 calls used to guarantee the original policy vote. At least 50,580 are necessary against arbitrary independent unknown votes. This is a reason to use the observations to seek better outcomes directly, without requiring the same vote.

## Would a higher score answer the user's question?

[Copying 1,800 questions](evidence/SALVIA.md) scored 37.87 F1 despite zero exact answers. The joint selector's advantage over the earlier display persisted after removing question words, but the strongest direct alternatives still led. [Choosing purchases by expected value](evidence/CRESS.md) took 9,890 replies and scored 16.00. The initial ranking with four exploratory purchases used 9,807 replies and matched or exceeded every primary score. A mixture at the proposed expenditure reached 17.08 F1.

## Where can we see more detail without recovering more evidence?

[The prefix measurements](evidence/TULIP.md) located 4,124 decisions that linear interpolation from a 16-word grid plus sentence ends got wrong, on 1,532 of 1,800 questions. Paying for those measurements changed mean coverage by −0.15 points [−0.41, +0.09] in the fitted response comparison. The selected nested displays held 706, 1,074 and 1,253 complete phrases. Direct methods at the same three widths reached 727, 1,085 and 1,257. All three maxima were also attainable by nested choices. Keeping every sentence raised final coverage to 1,259 and dropped first coverage to 679. The selected reader broke no original guard sentence, yet a wider vocabulary exposed missed markers on 137, 166 and 189 requests.

## Could the reader point to an answer inside the existing words?

[The highlight test](evidence/DILL.md) raised original answer F1 on unchanged MAGNOLIA displays from 15.09 to 20.35, +5.26 [4.52, 6.05]. Excluding question words it gained +1.11 [0.38, 1.86]. The strongest budget-matched direct highlight controls reached 25.57 and 22.68 on these respective measures, and generated answers could do better on the latter. A reference-assisted highlight on those very same screens could score 42.05, 46.83 and 49.37 F1. The actual reader had 7, 6 and 6 exact answers.

## How far does predicting individual answer words get us?

[The new book reader](evidence/MARIGOLD.md) chooses a literal answer within a nested display. It reached 33.29, 33.70 and 33.69 F1, beating the earlier highlight and reply menus at every width. Stronger direct controls reached 34.05, 34.00 and 34.10. Only six exact answers remained at each width. [The next panel](CARAWAY.md) adds 7,830 human-annotated requests with the original full sources, including refusals. All 4,177 questions in the earlier short-answer file are still in the denominator.

## How much exact recovery is possible?

[The full-book check](evidence/CILANTRO.md) found a missing reference word in 1,116 of 1,800 questions. Even unrestricted normalized sequence matching permits only 36 exact answers. The legal 48-word ceiling is 33 exact and 54.61 F1. The selected answer on the widest view scored 33.69. Given exactly those words a perfect selector could reach 49.68, leaving a 15.99-point opportunity before any retrieval improvement.

## Does retrieval help at the first position?

[On 887 selection questions](evidence/CARAWAY-LOCATE.md) with one human annotation each the transport model recovered 203 long and 157 short supports first, compared with 190 and 145 for direct rankers. Simultaneous lower bounds did not clear zero. Results were uncertain on the out-of-fold fitting split too. At 16 positions the shared direct order retained 401 of 419 long answers and a parent for 294 of 305 literal short answers. The main denominator is 887.

## Does a common law for short and long answers help?

[The selection split](evidence/CHERVIL.md) reached 41.72 exact long F1 and 21.14 short F1, below the strongest settings at 42.92 and 22.77. Only 178 of 305 literal short answers occurred in the proposal list. The [reader study](CUMIN.md) tests whether training on screened additional passages improves the supply of correct boundaries.

## Does a nested view solve the answer problem?

On [887 full-page selections](evidence/FENNEL-SELECTION.md) the selected display gained 2.48 points in complete short text over continuous anchors, but lost 2.03 to the strongest direct placements. Coverage rose from 151 to 203 as the screens grew. Correct literal pointers rose from 49 to 50. [Freeze](CARAWAY-LOCK.md) the 7,830-question evaluation before consulting its labels.

## Does zoom reveal evidence on a complete article?

[The public NQ development set](evidence/CARAWAY.md) retained every question. The [nested reader](evidence/FENNEL.md) exposed 1,923, 2,173 and 2,431 complete literal answers. Mean visibility rose 5.21 points against continuous anchors and fell 1.69 against the strongest direct placements. [Previous words](evidence/ANISE-LIMITS.md) made 171 independent wins impossible to recover at the last step. Only 87 of 3,340 literal targets had a question missing from the prior MRQA development work.

## Can the reader anticipate which words a longer answer needs?

[Planning the three screens](evidence/ANISE.md) narrowed the 224-word deficit against independently chosen screens from 155 complete answers to 13 across 7,830 pages. It cost 12 at 48 words. The mean gain over forward planning was 0.84 points [0.63, 1.05]. The gap to selecting the largest screen first was −0.004 [−0.132, 0.127]. Direct rules still led at every width.

## Can the reader learn where an answer starts and ends?

[One supervised pass](evidence/CUMIN.md) found the exact span on 64.38% of 1,499 held-back questions with positive contexts, up from 37.29%. The difference was +27.08 points [24.51, 29.69] over 10,000 paired title draws. Of the 406 net gains, 355 occurred in uncut passages. [Full pages](BORAGE.md) and [English transfer](GINGER.md) require locating the evidence among distractors.

## How much does widening the quote help?

[The protected radius test](evidence/SORREL-LIMITS.md) gives an oracle access to every label and preserves all previous successes. Choosing the best expansion of the field's leading guess can recover at most 34, 91 and 147 answers. A choice among all guesses gives 596, 662 and 620. Wide and narrow guards impose different ceilings.

## Can the guarantee on a field transfer to the answer?

[Within each passage](evidence/SORREL-ORDER.md), the projected probabilities improve the combined squared score on 6,797 of 7,830 examples and harm none. Choosing by the revised containment probabilities loses 26 hits on balance. Raising parent forecasts alone lowers the overall mean even further but worsens 5,559 pages.

## How far have we pushed the resolution of the answer field?

[The original full-page field](evidence/TARRAGON-RESOLUTION.md) represents 247,106,150 fine answer states over 7,830 inputs, with up to 85,872 in a single solve. Grouping by equal measurements reduces the number of latent variables by 151.05×. The largest discrepancy upon re-expansion was below $10^{-15}$. This result requires the internal relative weights. Its user-facing value depends on how well the states predict human answers.

## Do short answers and complete sources improve together?

[Supervised reading](evidence/BORAGE-SELECTION.md) improved answer scores on selection. [Solving over intervals](evidence/TARRAGON-SELECTION.md) had a smaller effect. On [1,031 English transfer requests](evidence/GINGER.md) the trained field issued 263 short replies, getting 115 right. A stronger original direct rule issued 557 and got 180 right. The [expanded display study](evidence/TARRAGON-ENGLISH.md) found 447 complete human answers at 224 words against 446 for the strongest direct rival. The paired interval includes zero, and it lost at both shorter widths. Relative to the earlier planner, the full-passage count fell from 399 to 197.

## What changed when we gave the same sentences to a larger model?

[DAISY](evidence/DAISY.md) got 459, 510 and 502 complete groups of 2,057 at 48, 112 and 224 words. With all text visible the larger reader kept the old answer in 785 of 1,107 cases requiring a reversal. Training on paired changes helped one matched setting, but the strongest ordinary rules led by 0.18 points on average, with an interval spanning zero.

## Where can new excerpts help?

**Which part of zoom needs to change?** [Even a perfect choice among the earlier safe layouts](evidence/SAFFRON.md) cannot beat the strongest direct counts. [A search over all legal positions](evidence/BASIL.md) raised the answer-key limits by 394, 325 and 271. Matching the earlier protections while gaining 178, 134 and 107 net answers would put the system ahead on counts. That is about a third of the remaining feasible opportunities. Statistical confidence and semantic fidelity would still need separate checks.

**What did we actually recover?** On [7,830 human questions with distractors](evidence/BORAGE.md), training the reader and refitting lifted exact short-answer F1 from 26.59 to 34.87. The strongest direct comparison was 35.37. [Holding the trained reader, the equation and the word budgets fixed](evidence/TARRAGON.md), retaining 128 intervals instead of 24 added 21, 31 and 35 complete visible answers. All three gains survived the simultaneous check. The best direct choices still led. [Preserving every previously visible complete public passage](evidence/SAFFRON.md) added 8, 15 and 14 complete human passages with zero losses. The direct regression tied the expanded regression.

**A compact reader still needs help with the words.** [The source decision](evidence/SUMAC.md) improved to 93.36% against 82.03% for the earlier confidence rule on 1,024 supplied pairs. Answer F1 was 65.83 against 66.76 for that rule and 89.85 for the full adapted reader. Even forcing the correct passage gave only 68.83. Removing all local detail cost 18.08 points on the larger SQuAD diagnostic. The last increment to individual-token precision did not help reliably.

## Does a perfect placement search rescue the current ranking?

[PEPPER](evidence/PEPPER.md) attained the best feasible sequence of successes in a fixed predicted order. On 7,830 questions the converged field gained 0.18 points [0.05, 0.31] on average over a single update. The strongest direct choices remained ahead by 2.07 points [1.80, 2.43]. The order can displace useful evidence, even when every earlier complete passage is protected.

## How often does the answer even reach training?

[The new 16-crop panel](evidence/ALMOND-INPUTS.md) spans 10,946 fitting questions and 1,448 checks. Of 3,721 annotated text answers, the first crop contains 1,665 and the list contains 3,440. In the actual four-crop fitting groups 78 questions repeat a positive coordinate, limiting the direct reach of a duplicate correction.

## Does adaptation help before the first full read?

[The half-read test](evidence/MANGO.md) gained 5.31 F1 [4.04, 5.93] over its 1,764-entry fixed comparison at the same mean work. Low-locator F1 was only 14.22. The choice using the converged field at two reads preserved the four means but trailed the equal-count comparison by 0.16 points. The compact proposal networks still require time.

## Do the earlier adaptive gains survive stronger controls?

[QUINCE](evidence/QUINCE.md) · [Plan](QUINCE.md) · [Second queue](results/quince_check_paired.csv) · [Cost certificate](results/quince_check_frontier.csv)

Rebuilt every fixed depth on the same 2,048 questions, giving each ordering the earlier rank adjustments, compact proposals and shortened paid reads. Against 54,404 entries the earlier half-read gain was 5.18 F1 [3.75, 5.85]. At two reads the selected equilibrium lost 0.30 [−1.43, 0.30]. The strict and one-point mixtures cost 1.7693 and 1.5016 respectively. Even the latter can use full paid readers throughout. Read counts alone cannot settle wall time.

## Should an uncertain question hold the queue?

[PAPAYA](evidence/PAPAYA.md) · [Rule](PAPAYA-ORDER.md) · [Paired scores](results/papaya_check_paired.csv)

At exactly 0.75 full reads, the risk-based ordering spent 855 of 1,536 on attempts beyond the first. Limiting each search to two allowed 503 more questions to receive a first read and raised F1 by 4.74 [3.91, 5.64]. This alternative won at equal work on both queues but missed the overall answer floor and transferred poorly on one hard subgroup. The selected policy and main comparison also failed.

## Does every sample get its own reading budget?

[GUAVA](evidence/GUAVA.md) reran both priority orders for all 43 policies inside 10,000 paired draws per queue. The cap of two retained a 2.69-point second-queue gain [1.06, 3.48] over the best equal-work mixture. Reallocating moved its F1 by 0.46 points on average in absolute value. The original quality failure remains.

## Which request should receive the next purchase?

[LYCHEE](evidence/LYCHEE.md) spent 260 of 1,536 calls on repeats, compared to 855 in the original queue. At equal work the new policy gained 2.93 points [1.91, 3.49] against the best fixed mixture. The change over the earlier cap of two was uncertain. Neither the price nor the hard-group requirement cleared on both queues.

## How many answers would a perfect selector need to change?

[FIG](evidence/FIG.md) held the same routes fixed. A chooser with the answer key could meet both one-point targets using 14 and 12 changes to the first proposal or an already-paid reply. A chooser confined to the best available words at the delivered address cannot meet the first hard-group target.

## Did training complete groups keep meaning intact?

[MYRTLE](evidence/MYRTLE.md) gained 14 correctly changed scope pairs at full context but lost 22 pairs that needed stability relative to ordinary training. Across screens it averaged 22.22% complete groups versus 24.96% for the reselected best (−2.74 [−4.72, −1.35]). Exact repeat at the original batch sizes coexists with one different decision each for the two main readers in a padding check of 512 inputs.

## Can the compact reply compete after paying for a new answer?

[MINT](evidence/MINT.md) gave all 76,800 additional combinations to fixed competitors. A choice from the first queue at 1,664 calls gained 2.79 [1.72, 3.25] F1 on the second versus the new equal-work comparison. Quality averages passed the one-point criterion on both queues, with only 1.846× fewer calls on the second. Its hard-case interval was wide and the change in F1 from the final rule alone was uncertain.

## Can the reader protect a rare low-ranked answer?

[APRICOT](evidence/APRICOT.md) won at equal counted work. The primary at 1,504 calls scored 58.73 hard-case F1 but lost 0.71 [0.33, 1.46] overall against the previous ordering. The selected rule spent only 129 repeats but lost 17.72 hard-case F1 [3.35, 38.10] on the second queue.

## Does fitting whole groups explain the improvement?

[Combining readers](evidence/LAVENDER.md) got 540, 596 and 584 of 2,057 groups right at 48, 112 and 224 words. Relative to earlier readers the minimum paired gain was +2.33 points [0.24, 3.26]. Relative to new ordinary competitors it was −0.78 [−2.47, −0.73]. The ordinary reader using previous scores kept 461 groups correct at every width, against 377. All 7,240 items count.

## Does recognizing stable answers close the 129-read gap?

[The exact disagreement calculation](evidence/NECTARINE.md) tightened 696 comparisons of 49,152 on the second queue. Its primary gave 84.84 F1 and 47.62 on the low-locator group with 1,535 calls. None of the 81 reported configurations there met all four one-point targets. At 1,664, the F1 difference from the earlier bids was −0.006 [−0.114, 0.121].

## Does beginning a quotation identify both ends?

[The first four fitting books](evidence/HAZEL-FIRST.md) had 83 possible references among 120 questions. A six-token direct forecast identified 30 starts. Four conditional guesses included 53, but the preferred stops yielded only 23 exact pairs across these alternatives. Keep the censored survival mass.

## Can the reader recover what it did not measure?

[SYCAMORE](evidence/SYCAMORE-CHECK.md) found 520 first words and 497 last words on 720 fitting requests. Complete exposure occurred on 487. A protected proposal addressed from the same blocks but allowed to grow can contain 378, 512 and 539 targets at 48, 112 and 224 words with the answer key. The screen score and a literal comparison agreed to within $10^{-13}$ on all 72 fitting probes. These are opportunity counts and arithmetic checks.

## Does stronger sentence protection compile?

[The four-book rehearsal](evidence/SYCAMORE-PILOT.md) verified 259,200 marked fitting displays. All ordered policies retained all earlier source positions. The broader cue audit flagged no full-sentence views and 16,554 of 129,600 views under the narrower lexical protection. Empty views count as failures. No generalization claim follows.

## Can semantic zoom repair a hidden edit?

[THISTLE](evidence/THISTLE.md) finds 333 conflicting groups at 48 words, 35 at 112 and none at 224 among the 2,057 groups. The upper limit for the three allowed responses rose from 1,691 to 2,024 groups, while the actual grouped reader moved from 540 to 584. If permitted all related texts and labels, whole-sentence selection could expose every required difference for 284 more groups at the short width.

## Does the isolated selector expose the changed sentence?

[CATNIP](evidence/CATNIP.md) recovered 58 groups at 48 and 14 at 112 in net counts. The joint selector still trailed the strongest direct alternatives by four and six groups. All 100 nested layouts preserved every earlier word. The full view was already complete.

## Did training on competing locations improve recovery?

[ALMOND](evidence/ALMOND.md) reached 41.70 short F1 on 7,830 pages against 34.87 earlier, +6.82 [5.43, 8.22]. Its gain against local normalization was +0.39 [−0.53, 1.32]. One update achieved 41.74. At 48, 112 and 224 words the fixed nested screen showed 2,313, 2,489 and 2,638 complete answers. The strongest direct choices reached 2,453, 2,669 and 2,848.

## How close is the count result to real service?

[PANSY](evidence/PANSY.md) selected an ordinary conditional forecast on the first queue. On the second it used 1,535 reads and reached 85.37 F1 against 81.67 for the best equal-work mixture, +3.70 [2.65, 4.12]. At the four one-point means the cheapest fixed mixture cost 2.00090× as many reads. The primary missed the F1 floor and no transfer rule passed strict quality. Uncertainty on 27 difficult requests and end-to-end time remain open.

## Does the cheapest qualifying alternative stay expensive?

[SUNDEW](evidence/SUNDEW.md) repriced 131,316 fixed choices on each paired draw. At 1,535 reads the four one-point quality floors passed in 3,284 resamples of the second queue. The cheapest fixed mixture cost at least twice as much in 3,620. Both conditions held in only 80. The equal-work F1 advantage held in all 10,000. The original improvement in counts is fragile.

[Using one compact candidate](evidence/CHERRY.md) instead of eight changed four returned spans on the second 2,048-question queue at 1,535 full reads. F1 was 85.39 against 81.67 for the best equal-work mixture. The change from 85.37 with all candidates was +0.016 [−0.164, 0.154]. Only 86 of 10,000 draws sustained the joint threshold.

[Dispatching only necessary actions](evidence/AMARANTH.md) reduced 1,535 single-action dispatches to 15 and 13 rounds on two queues of recorded replies. The scheduler matched every reference choice across seven allowances and four bounds. This leaves call counts unchanged and needs a fresh service clock.

[Separate physical constraints and ranking](evidence/GINKGO.md). At 48 words the wider guard accounted for −1.73 points in fixed-reader coverage and nesting for −0.01. At 224 the effects were −1.02 and −1.61. Of the leading direct hits, 121, 84 and 45 cannot fit with the wider guard on those same pages. All 7,830 rows remain in the main comparisons.

[Exact sets of answers](evidence/MULBERRY.md) brought the maximum recoverable count from 2,399, 2,512 and 2,638 to 2,675, 2,802 and 2,935 with the key and no new crops. A reader must realize over 97% of the last figure to lead the observed direct screen in simultaneous naming and display.

[The complete-answer model](evidence/LUPINE.md) recovered zero multi-part answers on 7,830 pages despite 144 supported cases. A long optimization recheck changed two delivered answers. [Supplying the outer endpoints](evidence/CHICORY.md) with the count raises the bound to 109 lists against 49 for the count alone. These last two values require the key.

## Does the trained reader recover the gaps?

[LINDEN](evidence/LINDEN.md) trained five variants for two passes each on 37,273 questions. The distance-based rule lowered validation loss and gave 86.91 F1 on the familiar 1,024 held comparison pairs, +0.11 [−0.47, +0.70] versus no adapter. The strongest of 127 controls at the same endpoint fraction used full computation. After repricing, the best of 95 at the same or less active and padded arithmetic gave 87.03, −0.12 [−0.86, +0.14] for the proposed rule. No complete-service claim.

## How many examples can teach the reader about answer gaps?

The [OREGANO pilot](evidence/OREGANO-PILOT.md) found usable whole-answer targets for 308 training and 37 checkpoint-selection lists. Counting all appearances gives 314 list crops per training pass. Gradients agreed with independent reference calculations and repeated updates. The fixed comparison uses these same inputs to train on separate roles and on the complete equation.

## Does exposure predict correct answers on edited passages?

[JONQUIL](evidence/JONQUIL.md) re-read all new views with two readers. The primary got 447, 465 and 472 groups right of 2,057 at 48, 112 and 224 words. The average change was +0.21 points [−0.26, +0.68] against the earlier display on the same reader and −0.96 [−2.54, −0.19] against the best equipped alternatives at the same cost class.

## Can the reader notice an edit and miss the answer?

[Yes](evidence/EDELWEISS.md). On 1,107 scope changes, the joint reader was correct on both versions 236 times. Shared preferences selected with an answer key could in principle handle 736. The best existing joint ensemble reached 285 with a ceiling of 831. All comparisons retain unsupported references. [The shape audit](results/edelweiss_repeated.csv) found a numerical discrepancy on 11 question groups. A separate [replication](EDELWEISS-DEVICE.md) fixes the shape for each sequence.

## Does learning the direction of a change also solve the question?

[The conditional likelihood trial](evidence/HIBISCUS.md) missed by 1.36, 1.17 and 1.31 points versus 938 alternatives. Its selected policy recovered both answers on 286 of 1,107 scope pairs versus 280 for the selected direct rule. The two strongest longer-view controls both used earlier observations.

## Can model-generated quotation boundaries recover complete phrases?

[The 16-book validation](evidence/SYCAMORE-CHOICE.md) selected 182, 293 and 335 of 480 phrases against 194, 297 and 338 for the best direct comparisons. Six empty short views count as misses. The 60 evaluation books are separate.

## How much information is in previous responses?

[The history intervention](evidence/BALSAM.md) improved all 36 paired direct refits at 224, with a best-to-best difference of +1.07 points [0.10, 2.33]. The frozen choice missed on all 157 supported scope changes involving unknown, despite 123 positive responses. The shorter widths and the selected rule failed the paired test.

## Can the reader recover unknown answers by adjusting its preference?

[The global threshold trial](evidence/CALENDULA.md) restored 92 unknown answers and lost 135 correct binary answers at the development frequency. No threshold on any of the 72 tested score models could win at 48 words. Two new direct rules reached 611 groups each at 112 and 224.

## Can the reader tell when a question is unsettled?

[Offer-specific evidence](evidence/BEGONIA.md) restored 36, 38 and 40 unknown answers while displacing 55, 77 and 75 correct yes/no answers. It completed 513, 579 and 583 of 2,057 groups against 564, 615 and 614. At 224 words it completed one of 157 changes involving unknown. [The proof](THEORY.md#1010-withholding-a-particular-yes-or-no) states the condition under which two separate conditional odds suffice.

## Can we change the evidence a model learns from?

[LOBELIA](evidence/LOBELIA-PILOT.md) starts from 4,977 pairs of training versions with conflicting supported labels. Just 4,155 have distinguishable token inputs at 48 words. Independently, the [structured answer fit](evidence/OREGANO-FIT.md) improved mean complete-answer loss from 0.447 to 0.381 at the chosen epoch. Both results concern training and validation.

## Can the allocator be audited without a full answer table?

[The exact union](evidence/PECAN.md) covers 10,000 second-queue draws at a budget of 1,535 with 191 additional observations. Even though 4,786 draws asked for a reply outside the paid path, all are recoverable from that small set under the immutable-reply convention.

## Did the numerical discrepancy explain the loss on negation?

[The rerun](evidence/EDELWEISS-DEVICE.md) gave identical scores for every repeated input under fixed shapes. [Refitting on the corrected scores](evidence/HIBISCUS-CANONICAL.md) changed two group totals by one and retained every selection. All three paired intervals against the strongest contemporary controls remain below zero.

## Does the integrated reader reproduce the paid replies?

[The 17-request pilot](evidence/CASHEW-PILOT.md) matched both independent decoders at every purchased location. All archived bids changed slightly. The writer also added 252.5 MB for context. Neither a counted benefit nor this cold pilot establishes a speedup.

## Can the direct controls skip work too?

[Eight strong fixed implementations](evidence/MACADAMIA.md) reproduced every archived article score. On the second queue 207 depth-two settings met all four one-point floors. Include compact omissions and conditional acquisition in the comparison.

## How many lists reached the screen?

[The new list objective](evidence/OREGANO-ANSWER.md) raised short-answer F1 from 34.24 to 37.07 under the same decoding rule. The strongest direct score was 41.74. The primary got two of 198 lists exactly right and delivered one after filtering. Pre-abstention pointers still trailed at all three widths.

## Which adaptive gains survived an actual run?

[The delivered reader](evidence/CASHEW.md) spent 1,535 full reads over 2,048 questions and beat the best equal-work mixture by 3.71 F1 [2.63, 4.14]. The ratio of counted calls was 2.0009 at one point, with only 86 of 10,000 joint passes. A fresh index and service took 31.27 seconds during concurrent inference. Strict quality failed.

## Can any count correction suffice?

[The answer key](evidence/JUTE.md) can choose the number of components on every question and still trail by 8, 11 and 11. Allowing choice of the source window as well raises the exact numerator from 1,556 to 2,203. [The direct deployment pilot](evidence/MACADAMIA-PILOT.md) recovered all archived actions for 17 implementations on 17 separate questions.

## Does the choice of location need to preserve repeated wording?

[The bank of source locations](evidence/KAPOK-BANK.md) has 2,568 possible exact answers. The 48, 112 and 224 ceilings are 2,245, 2,346 and 2,473. Deleting all choices with repeated wording would forfeit 902 of the 2,568. The second single-answer rank adds 164.

## What did increasing resolution recover?

[Eleven placement grids](evidence/KAPOK-GRID.md) support 1,606 correct 48-word answers at step 64, 2,221 at step 16 and 2,242 at step one. The final refinement recovers at most 21, 9 and 3 at the three widths. These are upper limits with reference access.

## Does predicting the probability of complete visibility beat direct placement?

[The 752 new policies](evidence/OREGANO-ZOOM.md) yielded 2,327, 2,582 and 2,805 complete answers for the primary. It gained 53 and 34 at longer widths over the best earlier matched controls. Including new controls left gaps of 17, 24 and 10.

## Does a spatial loss locate better answers?

[KAPOK](evidence/KAPOK-PREDICTION.md) fitted 16 models twice. The chosen rule found one correct required list among 198. Over all 7,830 questions it correctly nominated an answer that could fit on 1,329, 1,396 and 1,483 screens. The best direct rules reached 1,356, 1,430 and 1,514. The differences were negative in every simultaneous interval. [MORINGA](evidence/MORINGA-PILOT.md) certified the predicted optimum on eight unmarked fitting questions and left a small mean gap across all 128. It does not certify human relevance.

## How much does original document structure matter?

[NUTMEG](evidence/NUTMEG.md) restored boundaries from all supplied page blocks. Keeping the original cue sentences and additional hard markers intact recovered 62, 46 and 29 possible complete quotations. More liberal boundaries recovered 342, 276 and 147 but can divide prior protected sentences. A change to the set of allowable boundaries cannot establish an improvement on the older test.

## Can the verifier compare the three service families?

[The receipt check](evidence/MACADAMIA-FIXTURES.md) recovered all 786 prior pilot replies and their charges. The [new comparison](MACADAMIA-TIME.md) adds three allocation limits, rebuilds every collection twice and records both setup and service. No speed comparison follows from checking old traces.

## Can the reader's own prefix give us a search representation?

[The reverse experiment](evidence/TAMARIND-READ.md) separates retrieval training from answer training. Two pooling rules in a single reader pass recorded 69,008 sequences. Repeating 36 full batches from the beginning, middle and end of the archives gave identical values. Selection must now use exact search addresses.

## Does more accurate placement improve what gets read?

[The final MORINGA comparison](evidence/MORINGA-ZOOM.md) verified 348 new layouts per question on 7,830 pages and graded them with the 2,798 earlier policies. The 17-sweep choice showed 2,302, 2,539 and 2,771 complete answers, trailing the 1,459 equally protected direct methods by 42, 67 and 44 hits. Tightening the solver gap from 0.02103 to 0.00209 added zero correct named answers.

## How far does retrieving with the answer model get us?

[The reverse search](evidence/TAMARIND.md) used 636 settings. On 9,498 questions the selected representation lifted BM25 by 1.78 points through eight but lost 1.94 [1.45, 2.57] against the best direct competitor. Removing the lexical part made the source floor impossible on the smaller queue. With the lexical part there is room for 68 errors among the reachable sources at strict quality.

## Can the allocator be rescued by choosing a different total allowance?

[The exhaustive stopping comparison](evidence/BAOBAB.md) preserved both historical routes and every grade. The most favorable fixed budget on queue two met all three conditions at one point in 119 of 10,000 resamples. Knowing all replies and choosing a separate stop in each draw raised that to only 437. The score for the old 1,535 setting was 86.

## Can an exact quotation still omit a cue?

[The conservative layout](evidence/NUTMEG-ZOOM.md) recovered 59, 50 and 29 new literal answers and lost 5, 3 and 5, but 41, 34 and 25 gains omitted a marker protected by the earlier wide rule. At 224 words no net gain survived the omission check. No original or hard cue was omitted under this version. The 129 comparably nested direct alternatives led at all three widths.

## How many of the 586 retrieval misses can better search fix?

[The source audit](evidence/YARROW.md) reconstructed 10,000 earlier ranking summaries. The correct address was already reached for 519 out of 526 impossible literal targets. Of all 526, 470 have the same contiguous tokens at their original address. The first recall gain was +2.50 points [1.40, 2.90] against the best of 19 other rankings, while the top-twenty gap was zero. Keep all failures.

## How many short views were missing before the chooser ran?

[The proposal audit](evidence/YARROW-VIEWS.md) reconstructed 20,295 settings on 60 evaluation books. Of 1,185 phrases that could fit at 48 words with protection, 879 appeared in proposed views and all 879 could appear in nested paths. The selected reader showed 720. The unchanged views also showed 112 additional aligned phrases when measured by contiguous tokens. The direct controls still led.

## Can the reader see both ends of a phrase across internal cuts?

[The new whole-passage measurements](evidence/MIMOSA-INPUTS.md) checked 27,845 windows against the original book slices. On 24 fitting books, 28 of 554 proposed exact phrases crossed a core boundary. The reader keeps those targets intact during training. With the additional 124 contiguous token sequences, 32 cross an internal cut. The test retains the original strict criterion.

## Does attention to the edited words pay off on development?

[Five independently reopened fits](evidence/LOBELIA-FIT.md) reached 353, 359, 370, 363 and 364 complete group views out of 984. Training to prefer the right direction led overall. The designated local intervention led at 224 words and did worse at 48. These counts selected epochs and do not establish generalization.

## Does competitive training improve search with shared states?

[The correction](evidence/TAMARIND-RESIDUAL.md) gained 1.57 points [1.08, 2.07] over word search. It lost 0.35 [0.15, 0.54] against an otherwise matched ordinary fit and 2.15 [1.58, 2.79] against all direct controls. The 2,048-request source ceiling remains above the floor, without evidence of a complete service gain.

## How far does the new quotation reader reach?

[Training](evidence/MIMOSA-FIT.md) compared 16 models, seven joint and one independent for each teaching signal. The joint readers cover 242,474,580 intervals per training pass. Every saved parameter set reproduced. The simplest length-conditioned endpoint control had the lowest final training loss in each group. [The test](MIMOSA-VIEWS.md) requires all widths to beat the strongest matched and earlier controls.

## Does the additional teaching signal help?

[The 54 development settings](evidence/MIMOSA-CHOICE.md) include all 480 questions. Adding aligned teaching to the transport model moved the mean probability of no match from 23.81% to 3.31%. The target frequency was 23.75%. Exact hits among the first 1,024 options stayed at 362. The reader still has to turn those alternatives into useful displays.

## Does locating the edit help?

[The grouped English reader](evidence/LOBELIA.md) improved on 2,259 older settings by +3.89, +5.20 and +5.74 percentage points on all-version accuracy. The three adjusted lower bounds were positive. The localized training intervention lost −2.19, −2.87 and −2.97 points against the new direct controls. Even the grouped reader failed to retain a previously correct answer for 660 individual requests during expansion.

## How many candidates did the display need?

[For 480 development requests](evidence/MIMOSA-VIEWS.md) the complete sentence distribution and a truncation to 1,024 intervals each reached 167, 286 and 322. A direct control chosen by worst deficit got 180, 284 and 322. All 384 ordered configurations retained the source words. The solver certified optimality on 477 of the 480 primary displays, while the mean predicted coverage exceeded literal coverage by 12 to 21 points.

## How closely can we check one restored interaction?

[Single-precision checks](evidence/HORNBEAM-PILOT.md) agreed with a separate softmax to within 0.000005. The masked half-precision calculation on 32 pairs preserved every endpoint in the pilot. Changes to 154 scores show why a separate masked control is necessary.

## Does a direct model have the same ordering information?

[The reading history audit](evidence/PALMETTO-INPUTS.md) reproduced every pairwise area to within $4\times10^{-15}$. For at most three distinct nonempty views the same values come from direct history products. A measured difference could still support the way the model learns with a compact feature set.

## Is the quotation in the candidate list?

On 1,800 requests, [the interval reader](evidence/MIMOSA-FORECAST.md) included 1,409 targets among the first 1,024. Of the other 391, 299 had no literal target and 78 were outside the five passages. Choosing the best nonempty interval recovered 433. A simpler additive score recovered 446.

## Can order explain the gain on negation?

[The ordered model](evidence/PALMETTO.md) got every answer right on 682, 801 and 806 groups, compared to 709, 823 and 835 for the best direct methods at each width. It did better than the older readers, with eleven input streams. Only 14 of 431 unknown answers were recovered at 224 words.

## Does repairing one layer restore a skipped word?

[The new message](evidence/HORNBEAM.md) lost 0.75 F1 [0.29, 1.83] against the strongest of 172 registered alternatives. Storing the collection at one depth cost 233 MB. With the build charged on this panel, active work rose from 33.04% to 69.32% of a full pair reader.

## Can extra readings isolate a qualification?

[The subset census](evidence/LANTANA-INPUTS.md) checked all ordinary views and their visible subsets. The short menu is exact for at most three sentences and for diagonal effects with only pair interactions. Serving it at all widths takes 4.98 times as many tokens as ordinary expansion.

## Can the source constrain confidence before a reader sees the target?

[The consistency index](evidence/ACACIA-INPUTS.md) enumerated possible outcomes for a median 237 distinct views per development question. Repeated words and partial-word matches count. The [finite bound](THEORY.md#1034-a-certificate-at-any-numerical-stopping-point) permits rejecting a probability update before seeing the target.

## Does the comparison service reproduce all programs?

[The rehearsal](evidence/MACADAMIA-REHEARSAL.md) rebuilt the collection and checked all 31 policies in two orders. With 17 requests per policy, all 1,054 deliveries and the costs reproduced. No speed conclusion follows.

## How good were the input probabilities?

[The six-model mean](evidence/ACACIA-FORECAST.md) scored 0.170568 against 0.170746 for a ridge fit. Each held-out development target agreed with the visible words and the inventory of possible outcomes. All twelve forecasts remain eligible controls.

## Where did improved probabilities fail?

[The correction](evidence/ACACIA-DECISION.md) changed 239 of 480 short displays. One gained a correct quote, seven lost one. Nested expansion preserved every earlier word. The best direct totals were higher at each budget.

## How far does finer evidence resolution help?

[The 60-book whole-sentence test](evidence/MIMOSA-BOOKS.md) found 700, 1,105 and 1,271 complete quotes out of 1,800 with zero loss of prior words. Direct alternatives still matter. The primary trailed the best counts in its own set of 480 policies.

## How much room remains under a guarantee of no lost hits?

[The protected choice](evidence/DOGWOOD.md) recovered 198, 297 and 332 phrases on 480 development questions, equal to the oracle for this menu and guard. No earlier words disappeared on expansion. The direct controls still lead.

## Does a larger menu resolve the short-view loss?

[The whole-source oracle](evidence/IRONWOOD.md) could not improve a single 48-word answer while keeping all original positions. To match all three direct totals, a perfect selector needed permission to replace up to six proposed words before showing any screen. The new path stays nested.

## Does accepting identical copies suffice?

[The search over the entire book](evidence/BANYAN.md) resolved 232 remaining cases. Even after allowing any duplicate, retaining every possible earlier quotation could recover no more marks than retaining coordinates.

## How much work could a source-first model share?

[The unmarked input inventory](evidence/HEATHER-INPUTS.md) counts 10,430 distinct source locations among 15,000 retrieved pairs at depth five. A live service has to pay for storage, retrieval and every different question. These counts do not measure service speed.

[Two orders of the same 31 services](evidence/MACADAMIA-TIME.md) returned identical words, addresses and bills in 63,488 paired deliveries. The 1,535-read primary scored 85.39 F1 versus 81.57 at exactly the same fixed assignment cost in reads. It took 16.37 seconds against that assignment’s 14.36. The fastest fixed alternative passing all four one-point gates took 20.72 seconds. A smaller adaptive budget passed in 16.24 seconds. No strict win or twofold cost claim.

[Reselecting the cheapest competitor](evidence/CAPER.md) separately under the two overall limits and all four limits gave different winners. The primary's 16.37 seconds trails a 15.17-second fixed policy on the two one-point gates. That rival had only 21.83 F1 on the 27 later locations. For a twofold time win the primary would have 0.685 seconds left after setup, below the cost of search alone.

[Four actual passages](evidence/HEATHER-PILOT.md) gave an attention measurement with reverse-order agreement and a sampled CPU discrepancy below 2.1 × 10⁻⁷. Joint processing changed four hidden-state hashes but no winning next tokens. At 16 intervals the largest measured peak error fell to 0.000032. [Five-passage measurement](HEATHER-READ.md) will check stored word choices.

[Every sentence subset](evidence/LANTANA-CHOICE.md) gave 84,304 readings on development. The cheaper approximation preserved the total change but altered the individual contributions for 818 of 1,110 requests at the largest budget. It reproduced 148 complete groups against the primary’s 149 using the same parameters. Keep the two unconverged fits.

[One pair of extreme distributions](evidence/HOLLY.md) suffices for every display when the cells respect the quotation length limit. On 961,932 small checks in that range both bounds were sharp. Eleven upper estimates remained loose outside it.

[Opening the quotation](evidence/SYCAMORE.md) gave 744, 1,127 and 1,277 successes versus 784, 1,139 and 1,283 for the strongest direct alternatives. Adding 480 matched controls changed the mean difference from +1.35 [0.15, 2.13] to −1.07 [−1.85, −0.87]. One of 1,800 optimization gaps remained open at the registered search limit.

[Full-resolution forecasts](evidence/MIMOSA-PAIRED.md) recovered 700, 1,105 and 1,271 references against 784, 1,139 and 1,285 across 23,235 eligible settings. Eleven optimization gaps remained under the fixed cap. The 224-word rival includes an earlier independent field.

[Exact path verification](evidence/HOLLY-PATH.md) found zero disagreements in 157,807 decisions across 12,139 integer distributions. With only one cell per passage the ordered calculation settled 9,827 decisions immediately. The shared-run comparison gave no further reduction.

[The selected correction](evidence/ACACIA-BOOKS.md) guaranteed lower mean squared error on 1,799 questions, leaving one unchanged. A secondary corrected ridge forecast improved all 1,800. The selected nested reader recovered 787, 1,137 and 1,298 against 788, 1,157 and 1,302 in the registered pool.

## Do better measurements let us correct the opening?

On [60 books](evidence/PROTECTION-BOOKS.md), retaining all words in an initial draft while adding material allowed a whole-book oracle only 785, 1,143 and 1,303 complete quotes. More accurate measurement also has a cost. [A two-word grid](evidence/HOLLY-BOOKS.md) settled all but 35 paths without refinement but took 8.555 and 5.305 seconds against 0.608 and 0.573 directly for the same decisions. These are exploratory upper bounds and measured placement costs.

## Which gains survive the same constraints?

[The audit](evidence/LINEAGE.md) found an average deficit of 0.35 percentage points on 1,800 requests even when every competing selector had to retain all earlier words. A different four-book test found a derivative-training benefit conditional on query strength. Both strict and one-point service decisions are reconstructed from the recorded clocks.

## Which book retrieval scores are comparable?

The [independent grader](evidence/GUTEN-AUDIT.md) reproduced every saved retrieval score on the public release. The paper's means need reconciliation with the counts in that release. Of 2,001 correct first passages only 14 would fit whole in 48 words. For [all 3,000 questions](evidence/GUTEN-CONTROLS-INPUTS.md), an ordinary distance calculation recovered the analytic rankings. Removing proximity changed the regions presented to the readers for 2,997 questions.

## The comparison that changes the book result

[Opening separate passages](evidence/NOVEL-CONTROLS.md) still overcomes the geometric limit of one window. The original 54.27% at 4,096 words compares with 54.51% on identical proposals and 55.25% using more checks. Both differences include zero. On the 48, 112 and 224 schedule one competing rule averaged 11.61% complete source sets against 9.95% for the original. Complete paragraphs often cannot fit. This metric cannot certify an answer or its negation.

## How much of the attention gain belongs to derivatives?

The [new comparison](evidence/MATCHING.md) holds 399,360 bytes per book constant. A derivative fit led from 0.81% to 18.10% doubled questions in a two-distribution mixture. The best value-only writer led at both endpoints. All three winning records and the full log-mass rule still identified only 77 of 406 titles. A [role reversal check](../bookfield/ATTRIBUTION-ROLES-RESULTS.md) proves why a perfect equilibrium cannot correct the projected order of the two source sentences.

## Would a faster field make the full reader cheap?

[On 24 fitting books](evidence/HEATHER-TRAIN.md), the field used 107.72 of 10,028.52 measured seconds. Holding the other costs fixed, removing that stage entirely would give at most 1.011×. Of 5,760 top words only one changed with rounding. These numbers account for the capture phase under concurrent load. No evidence labels were used.

## Would one fixed correction per book suffice?

[All 154 score tables](evidence/TITLE-PAIR.md) support exact optimization of four biases on the evaluation labels. Even with this advantage the full operation only reaches 182/406 correct titles at ordinary strength and 193/406 at doubled strength. The best of the 72 same-size records gets at most 200 at either strength. Pairing two questions with their two true titles reveals some useful signal. This is a property of the saved scalar, leaving the full vector untested by this particular diagnostic.

## What can the second model recover on longer books?

[The four-novel transfer](evidence/RESPONSE-AUDIT.md) used the original generated velocity solver at eleven grid sizes. Replacing the 33-node query read with 65,537 nodes changed 51 top-three sets across four writers with no change in success. The best packed reader got 7 of 406 hits. The three short displays recovered at most 0, 0 and 1 complete evidence sets against 23, 48 and 92 for archived direct policies.

## Did the later applications still run the original solver?

[The history trace](evidence/HISTORY-TRACE.md) found no explicit call or copy of the original solver in the 25 pre-review application releases. It distinguishes the original coefficients retained as a control from the model that generated the lookup table. Other trained equations remained in use. Ten headline comparisons have been traced from the fitting or service code.

## Which alternative sets the limit on repeated inference?

[An earlier direct policy](evidence/SERVICE-TRACE.md) qualified in all three 10,000-request collections at a one-point allowance. Against it the queue reached 1.586× at a cost of 0.337 F1 points and a gain of 0.593 source points. Against the cheapest service sharing some learned features the ratio remained 0.999×. Strict parity failed. The primary combination of speed and quality failed in every pooled draw under either menu.

## Which operation mattered in scientific summary selection?

On [96 reassessed papers](evidence/PAPER-TRACE.md), the 7.08-point lead over Qwen became 7.02 with one weighted update. The mean advantage in independent reference similarity was +0.32 cosine points [−1.05, +1.63]. Across all 1,044 main papers solving instead of taking one update changed 437 paths but moved mean ROUGE-L by −0.02 [−0.12, +0.09].

## Could the previous experiment have missed the useful resolution?

[No larger spatial grid](evidence/GRID-LIMIT.md) can close the gap for this reader under the [numerical assumptions](GRID-LIMIT-BOUND.md). The best single generated resolution recovers any relevant passage in the first three for seven of 406 questions. Perfect per-question choice reaches 12 for a fixed memory, or 16 when free also to change writers, address construction and velocity model. The same address format with a simple mean gets 231.

## Are the external two-hop results still positive?

[HotpotQA is positive against one released file](evidence/PAIR-RELEASE.md) by +0.36 points [0.08, 0.65]. The local width-two comparison was +0.15 [−0.07, +0.36]. On the same MuSiQue questions, scoring against the authors' choices instead of our transfer changes +8.71 to −23.88 [−26.68, −21.09]. On 2Wiki the published output leads by 0.58. These are quality comparisons with published indices.

## Would a better final reader preserve the adaptive savings?

[The conservative early screen](evidence/PAIR-FALLBACK.md) preserved every correct released pair on HotpotQA. It needed 2,820 of 7,384 final decisions and 7,261 small-model calls. A simple gap policy got the same score with 3,075 final decisions and 3,982 small calls. On MuSiQue no mixture of the 50 choices could halve full decisions. These are replayed assignments.

## Does the stronger nonlinear equation justify the generator?

[The 20-book test](evidence/BOOK-ROOTS.md) recovered 424 supports in three for the 1,861 primary questions. Packed cosine found 1,000. The major losses were clipping and saturation. Solving only 6,674 of 9,212,068 candidates reproduced all exact top-three sets by [the threshold argument](BOOK-ROOTS-CHECK.md). The operation can be verified efficiently and still answer poorly.

## Can the reader tell when a negation changes the meaning?

With all sentence combinations and eleven streams, [the gradient method](evidence/LANTANA.md) recovered 665, 770 and 777 of 2,057 complete groups. The strongest comparison recovered 710, 823 and 835. Even a perfect common adjustment of answer preferences for the final view could only reach 820. At 224 words the primary scored 894 of 1,107 required changes in the right direction and answered both sides correctly in 426.

## Would the original attention operation do better at full size?

[Restoring both sides](evidence/RESPONSE-FULL.md) produced 4 top-three hits among 406 questions. Averaging hidden states found 231 at the same address precision. At higher precision the scores were 10 and 232. All four original successes were also successes of the packed hidden-state control. The error of fitted paragraph responses rose from 2.21% to 14.93% when measured against their within-book variation.

## How much of the first-passage score came from locations?

[Rebuilding all choices independently](evidence/GUTEN-CONTROLS.md) reduced the 100-question advantage over omitting the fifth score to 22 after reranking. The field and a Gaussian positional alternative each reached 2,001 of 3,000. The paired interval against the strongest direct choice includes zero.

## Did the equilibrium reader cause the adaptive gain?

[Replacing the second compact reader](evidence/SWITCH.md) retained +3.48 and +3.44 of the original +3.71 points over an equal-work mixture. At 1,535 full calls for 2,048 requests the original led the stronger replacement by +0.23 [−0.15, +0.41]. Joint one-point passes numbered 86, 45 and 38 in 10,000 article draws. All three kept the same initial locations. Only 38 answers moved after switching to one update. The two clocks per service varied with order.

## Did the correct negation benchmark change the result?

[The consistency rule](evidence/CONDA-SPLITS.md) requires all four versions to be present. The 2,057-group score remains a separate local measure. We matched the five public files to all 7,240 items and restored 3,177 archived settings. At 224 words the selected gradient reader answered all four versions correctly for 482 of 1,402 groups, versus 496 for the selected direct and 535 for the highest control. Gradient deficits against the highest control were 2.92, 3.92 and 3.78 points across the three widths. All simultaneous intervals exclude zero.

## Which decision moved the adaptive score?

[Exchanging the proposals and the assignment of checks](evidence/SWITCH-PATHS.md) attributed +0.237 F1 to allocation and −0.005 to the compact suggestions against one update. Both intervals include zero. Holding full-model observations fixed preserved the point estimates. Each of the 18 allocations had full coverage over all 10,000 paired article draws and the actual queue.

## Would a better stopping point be enough?

[Replaying every available prefix](evidence/SWITCH-LIMIT.md) exposed 63 passing equilibrium budgets on the original queue, from 1,473 through 1,535. The best common quota within that expenditure passed only 119 of 10,000 draws. Even granting perfect selection of any budget, later opportunities and any of nine pairings leaves at least 5,989 draws without a joint one-point solution. Individual labels let an evaluator retain 583 checks and reach 87.31 F1, a diagnostic excluded from deployment.

## Where can better selection stop helping?

[The measured reply sets](evidence/SWITCH-SUPPORT.md) permit a quality-only ceiling of 5,605 of 10,000 draws for equilibrium terminal answers and 6,614 for every actual span bought by all three services, with the one-point allowance. Opening additional candidates for the 27 cases with late locator ranks raises the latter ceiling to 9,992. Those queries come from 17 articles and overlap late retrieval in 21 cases. The diagnostic requires labels and ignores cost.

## Which checks were missing?

[The purchase trace](evidence/SWITCH-ACCESS.md) shows that each service opened all 27 late-locator questions and checked the correct passage for 17. On the 583-check prefix diagnostic, paying for 13 further calls to the marked passages raised difficult-group F1 by +29.82 points [13.12, 47.48] and the one-point joint count to 9,972. The evaluator needed answer labels. Before reading, the lowest 191 maximum source probabilities flagged 23 of the 27, leaving four out.

## Does the book score follow the edit?

[The two-edition diagnostic](evidence/SCOPE-PAIR.md) asked the same 1,568 questions of two collections of 700 passages. On 1,107 required changes, full log mass gave no correct pairs. The fixed derivative memory gave two directly and two with a 33-node generated grid. Even given both answers, assignment via the grid scored 50.32% [47.45, 53.18]. A neutral guess earned 49.46%. The generated solve took 17.05 seconds on prepared projections compared with 10.61 directly. The fitted coefficients took 399,360 bytes, about 403 times smaller than full keys and values.

## Did the one-read queue cut total time in half?

[The live test](evidence/QUEUE-LIVE.md) cost 166.98 seconds across three collections of 10,000 requests, including index construction and all new question inference. Eight reads took 769.875 seconds. The fastest qualifying alternative took 166.80 seconds. The queue met all four quality criteria on the observed sample but saved no time against that competitor. The queue spent 91.01 seconds on full reading and 75.97 on everything else. If only full reading changed it would have to get 12.24× faster to meet the 83.40-second budget.

The queue improved F1 by 0.83 points against the fastest fixed one-read baseline, which missed the quality criteria. Against the fastest qualifying competitor it gained just 0.08 [−0.05, +0.21]. At 84.90 overall F1 it trailed eight reads by 0.57 points. The small proposal informed exactly 30,000 full calls. Of the 30,000 requests, 8,424 received no full read and 3,930 received more than one. [The test on four fresh domains](evidence/SQUADSHIFTS.md) remains a warning about transfer.

## Does the earlier answer win on different material?

On [29 new articles](evidence/VANTAGE.md), stopping permanently at layer 28 and using the seven-forecast vote got **446 of 534 questions right**. The full model got 431. The gain of 2.81 points [0.56, 5.09] came with 22.22% less article memory and 1.289× faster total time. A raw layer-28 control got 431 right and was slightly faster. The separate adaptive flow retained 533 of the final 534 choices and required the full article cache. Its speed ratio fell from 1.300× after preparation to 1.105× overall. No comparison passed the twofold goal.

## Can we learn to choose without seeing the future?

[A new reader combining seven forecasts](evidence/COUNCIL.md) kept 1,549 of the 1,552 final answers while reducing question arithmetic by 22.7%. The advantage over fixed mixtures at equal arithmetic was 2.76 points for predicting the final answer and −1.81 for human accuracy. The best fixed human model, selected in hindsight at layer 28, scored 1,093 versus 1,062 for the full model. The best adaptive reader actually halving arithmetic scored only 581. These are exploratory replays on the same stories.

## Could a better stopping rule be enough?

[Even with perfect foresight](evidence/CREST.md), keeping all but 15 original choices allows at most 1.526× with the present forecast and exit limit, or 1.870× without it. The earliest match among seven forecasts raises the upper limit to 2.113× without the cap. This calculation gives the selector the answers for free. If human accuracy is the only goal, the seven-predictor upper limit is 2.731× under the one-point tolerances.

## How close is the whole-story design?

[The development test](evidence/HORIZON.md) used 86 stories withheld from fitting and 1,552 new questions. Each of 32 readers prepared its memory before seeing any of the questions. Increasing the average allocation from 96 to 768 interior keys lifted accuracy from 52.06% to 60.95%, a gain of 8.89 points [6.01, 11.91]. The full reader achieved 68.43%. The wider history corrected 205 choices and broke 67. It contained every earlier key. It stored more information and refitted the messages. Finer numerical sampling of a fixed memory cannot reproduce that intervention.

The 192-key deployment reduced storage by 28.31× and took 426 versus 610 milliseconds per question. Its writing cost reversed the time advantage. It was 105.30 seconds slower overall and lost 151 correct answers. The separate adaptive method with the full memory agreed with the original on 1,547 choices. Agreement was 0.69 points higher than the strongest fixed mixture at equal arithmetic [0.11, 1.14]. By human grades a fixed stop at layer 28 did better. The adaptive method's total speedup was 1.03×. These two intervals use 99% paired story resampling for the five planned comparisons. [Public replay](experiments/horizon_replay.py) and [results](results/folio_horizon_contrasts.csv) are available.

## What did the cache correction change?

The [cache audit](evidence/TRIANGLE.md) identified 253 potentially affected calls in 151 earlier request chains. We reproduced every one of the 600 archived answers involved in the replay. The correction changed 129 outputs. In a [second set of 228 questions](evidence/TURN-REVISED.md), increasing the evidence for the concise reader from 256 to 1,536 words now passes the original adjusted F1 threshold, with a gain of 3.518 points [0.029, 7.145]. The independent meaning criterion still fails. The correction preceded both complete-story pilots. The main passage-expansion and all-subset tests were outside this condition.

**The short-block rule passed its targeted test.** On [all 39 selected sessions](evidence/STABLE-RISK.md), ordinary reuse changed 10 answers. The corrected service matched all 14.32 billion stored entries, 23.70 million first scores and every generated token on the 156 requests. It took 491.40 seconds versus 494.09 for ordinary reuse and 863.22 from scratch. Ordinary reuse changed the first scores on all 39 affected requests, including 38 beyond the case that led to the test.

**Can we predict which changes of prompt shape matter?** A [rule using only the preceding prompt](evidence/STABLE-ONLINE.md) matched the minimum number of new prompt positions in all 684 sessions. A charge of 64 positions for each model call put it 0.134% above the relaxed lower bound. Preserving the short final call can help only if the other boundaries are free to change. On the [hardware test with 72 requests](evidence/STABLE-ONLINE.md#what-happened-on-the-device), the reader matched every checked entry and token. It took 224.28 seconds compared with 406.89 from scratch and 224.15 for ordinary reuse. None of the 72 prompts actually required a short-block repair.

In the [18-session timing test](evidence/STABLE-LIVE.md), the scheduled and paired fresh runs agreed on every measured cache entry, first score and token sequence. Reuse with planned cuts took 219.05 seconds versus 403.69 with fresh prefill, 292.68 with fixed blocks and 221.70 for ordinary reuse. The scheduler could see all four prompts before starting. Its 1.012× ratio over ordinary reuse is far below the repeated-inference goal.

## How much work survives a guarantee in arrival order?

[A reader that verifies some of its early replies](evidence/SENTRY.md) needed 4.72 of eight inspections on 5,527 questions. A fixed threshold used 4.86, and a method allowed to sample the queue in advance used 4.25. We proved an exact worst-case bound on the chance of returning too many different answers even on an unfamiliar stream. On six collections with 30,291 requests in total, expected disagreement was 0.47% overall and 5.85% on the 1,576 where the winner arrived late. These are counts from replaying recorded observations.

[Protecting every prefix of the late group](evidence/SHIELD.md) reduced expected disagreement there to 0.23%. Across those six collections the reader now paid for 7.84 of eight checks on average, up from 5.10. On the first four, the two-discovery policy needed 7.52. Requiring close agreement with the full reader did not improve answer F1 against the independent references.

[Allowing early decisions to resume](evidence/RESUME.md) when the reader had checked enough late cases helped more on large deployments. Keeping both guarantees, it used 7.523 instead of 7.841 reads over all six collections. On the first four it needed more, 7.702 instead of 7.525. A further restriction on the training proposals brought the large-panel figure down to 7.340.

[An unseen final score imposes a limit](evidence/CURTAIN.md). Suppose changing the last score could change the winner without affecting any earlier observation. With both promises, any reader buying a prefix in the same order needs at least 5.970 of eight reads on the first four. On all six the bound is 3.717, rising to 5.445 if the existing earliest offer times are retained. The next design must give the service more verified information, change how it reads, or adopt a different guarantee to cross those limits.

## Can a short first answer deliver twice the speed?

[Fourteen readers](evidence/COURIER.md) each answered 30,000 questions on three familiar collections. Their combined times include building and reopening the search index for each collection. The reference spent 814.55 seconds checking eight passages on every question. The fastest alternative meeting all four quality screens cost 265.11 seconds. The selected seven-layer opening took 245.63 seconds, for 1.079× [1.076, 1.082] against that competitor. Its F1 losses from eight reads were 1.07 points overall, 1.46 for 1,244 late sources and 3.68 for the 480 hardest placements. No strong twofold claim passed.

Could a faster common reading step make the difference? [An exact calculation](evidence/UNION.md) covers the entire range of common accelerations, while allowing the benchmark to switch. Across the new and previous 47 measurements on the same questions, a router with advance knowledge of every outcome could reach **at most 1.776×** by mixing whole blocks. The corresponding best cost today is 149.32 seconds. Halving the cost of the best qualifying competitor would require 132.56 seconds. A new representation or a different computation inside each block remains possible.

The [six-token diagnosis](evidence/STABLE-TAIL.md) located every difference in one 1,542-token prompt within its last six positions. Keeping those six in their own call restored the original state and answer while reusing the first 780 tokens. Changing the execution sizes of three attention operations reproduced the changed answer, without giving the model another key or word. This is a result on one case and one hardware configuration.

## How much information must a decision carry?

With five choices per question, the [minimum number of complete reads](evidence/CHANNEL.md) is 7.290 when only the returned rank and quotation length class can guide the lottery. Given every outcome in advance the minimum is 0.330. At an allowance of one passage, the action must carry at least 0.114803 more bits of information per question than the two visible features alone provide. This lower bound says nothing about the time to predict a useful signal.

[One yes/no instruction](evidence/SIGNAL.md) changes the minimum with rank and length to 0.938 reads. Even with perfect information at the sender it cannot reach 0.90. With three symbols the minimum falls to 0.372. At one read, a binary message is enough under a 0.8% independent flip rate and fails at 0.9%. With four symbols, the corresponding pair is 16.7% and 16.8% under uniform substitution of another symbol. Predicting these instructions accurately and cheaply remains open.

## Can we choose better passages from the outset?

[Predicting the human source](evidence/BEACON.md) used 2.167 full reads per question across 30,000 requests. All four quality measures were within one point of eight reads in each of the three collections. The best question-independent mixture among 27 fixed-depth plans needed at least 7.387 reads to meet those pooled quality requirements. The primary method predicting the full reader's choice needed 2.480. Neither passed the stronger uncertainty test. At one read the primary method gained 1.714 points of F1 against the best fixed mix optimizing average F1, while losing 35.24 points on the 480 hard questions against exhaustive reading.

A [model of competing answers](evidence/CANOPY.md) kept the F1 loss to 0.018 point using 3.323 reads. The probability of losing to *any* rival greatly improved estimates of smaller groups when the individual probabilities were known. When estimated on new questions, 64.04% of these pooled competition forecasts needed a correction for consistency. The gains were smaller. All these comparisons use stored outcomes, with the same retrieved candidates and complete numerical responses. Serving time is a separate question.

[Buying one response before deciding on the rest](evidence/LANTERN.md) reduced the earlier 2.480 full reads to 1.938 and improved ordinary F1 by 0.291 point. Holding the same price and position weights, revealing no information required 1.981 reads, versus 1.933 for one score bit and 1.938 for fifteen categories. The first bit mattered more than the finer detail. The primary method failed the stronger quality test. A secondary human-source variant with five score bins passed the four stronger quality checks at 1.956 reads. This is exploratory. None of the tested one-read settings preserved hard-question F1 within a point.

[Choosing again after every reply](evidence/TRAIL.md) saved 0.026 reads over two rounds at fixed price with a one-bit response. The extra choices increased the number of paid rounds by 0.675 and left hard F1 3.551 points below reading everything. Fixing the order and optimizing when to stop changed five purchase sets in 30,000 questions. A separate human-source version used 1.822 reads and passed all four pooled averages. It missed the stronger quality checks.

[Increasing the mesh from 8 to 128 intervals](evidence/PRISM.md) reduced the mean gap between executable and upper values 117-fold in the fifteen-category reader. The mean number of full reads fell from 1.921 to 1.908. Answer F1 went from 84.766 to 84.757. A further refinement to 4,096 on sixteen design questions bought the same evidence as 512 intervals in every case. The primary method failed the hard-case uncertainty threshold.

[A continuous model of the winning score](evidence/CHIME.md) used 1.670 reads with a direct forecast from the paid observation. It passed the four averages on all three collections. Its lower uncertainty limit missed on hard questions. The same model with fifteen states needed 1.948 reads. A secondary, simpler human-source decision passed the four stronger checks with 1.698. The distributions inferred from the paid replies were very different from those the model assumes.

**The same rule produced very different savings on other collections.** In [the transfer comparison](evidence/CROSSING.md) it took 1.868 reads on 10,570 SQuAD 1.1 development questions. The exact minimum for a mixture of the 27 fixed choices at the same four sample quality limits was 5.938. On 3,000 adversarial questions the costs were 4.165 and 4.603. Only SQuAD passed the stronger quality checks and showed an advantage in ordinary F1 over a fixed strategy at equal work. On adversarial questions, 36.83% of the reads were spent where the right source was absent. Even when it was present, work rose from 1.75 to 3.40 reads. These are replayed purchases.

In a [finite model of both purchases and answer choice](evidence/CEILING.md) the new test proved that stopping was optimal in 879 of the 1,092 cases where it was among the best actions. No false stop passed across 3,072 synthetic comparisons. The equal-fee version evaluated a sufficient test at 4,194,304 addresses in 4.01 seconds with a further 1.17 seconds for independent verification, after 0.13 seconds of preparation. This is one slice at a given incumbent. It does not answer four million real questions.

Allowing a paid observation to discredit an initial answer improved this certificate from 879 to [1,075 of the 1,092 optimal stops](evidence/SEPARATOR.md) on the same artificial decisions. Retaining the original inspection prices already gave 1,068. Solving the scalar criterion exactly gained one decision beyond eight bisections. A two-candidate example shows that some correct stops cannot be recognized by this type of certificate.

[Testing the stopping certificate on the learned model](evidence/VERDICT.md) settled 28,895 of 28,949 early exits in that model. On the original 30,000 questions the new reader scored 84.92 F1. Direct scoring of the same purchased answers raised this to 85.41. Neither cleared the uncertainty test on the 480 hard cases. Expanding the fixed competition from 27 to 54 reduces the earlier source reader’s saving to **3.80× on the original three, 2.54× on SQuAD development and 1.02× on adversarial questions** at the four sample quality limits. Only the first two had both stronger quality and an F1 advantage at equal work.

The [separate decision for the final quotation](evidence/TILT.md) reduced the best exploratory result to **1.452 reads**, with all four quality screens passing narrowly on 30,000 prior questions and a 1.16 F1 point advantage at equal work. The primary setting took 1.770 and missed the hard threshold. Giving the fixed readers the same priority order lowers their minimum at the four sample means again, to 5.037 reads on those questions, 3.588 on SQuAD development and **1.374 on adversarial questions**. The secondary method costs 4.061 on adversarial questions and loses at equal work. No selected method earned the one-read result.

On the separate set of 3,072 design questions, [all opening and continuation prices](evidence/SWEEP.md) require at least **1.272 reads** with direct scoring. Even an oracle that can choose among all paid replies surviving rank bonuses needs **1.111**. Letting it select any paid reply gives 0.995, or 0.912 with the option of keeping the initial quotation. Independent integer checks matched all four optima. These bounds cover the recorded family of purchases and four sample quality limits.

[Giving a reader the answer key for one decision](evidence/LEVER.md) lowers the direct minimum of 1.272 to **0.354** when it knows whether to start, and **0.719** when it knows only when to stop after starting. Perfect knowledge for both decisions reaches 0.288. The opening decision accounts for about 93% of the possible improvement under these orders. The remaining scientific question is how much of that gain an inexpensive predictor can actually identify.

[Distances from a proposed quotation to the question's words](evidence/NEARBY.md) lowered the mean squared error of predicted shortfall from 0.1216 to 0.1162 on cases where the free source was right. The estimate used more training examples as well. Matched fixed windows reached 0.1169 and the difference was uncertain. The quarter with the lowest predicted shortfall held 5.00% of possible positive repairs under the field and 4.93% with windows.

**The uncertainty calculation costs much less than the reader.** [A factored computation](evidence/FAST-QUOTE.md) reduced this part from 204 to 33 ms versus compiled enumeration on the 3,072 design requests. Seven of the 73,728 continuous measurements changed slightly. All prices and decisions matched. On the same numerical reader, the [GPU solver](evidence/FAST-QUOTE.md#can-the-equation-itself-be-evaluated-faster) cut proposal time from 0.651 to 0.492 seconds versus solving the path on the host. One price changed. All spans, purchases and final choices agreed with the 4.250-second PyTorch implementation on one CPU thread.

**Fewer waits with the same purchased answers.** The [new scheduler](evidence/RELEASE.md) finished all five queues in 87 rounds instead of 249, with a final proof that every purchase was correct and no extra calls. The schedule that guarantees agreement in advance took 167 rounds. Geometric scheduling saved 4.71% of padded tokens. Its measured 1.64× host replay advantage excludes neural inference.

**All four pooled quality checks passed at one full read.** [The revised reader](evidence/CONDUIT.md) used the uncertainty of its proposed words to set the budget for each question. On three queues of 10,000, it reached 84.91 F1 versus 84.07 for the strongest equal-work mixture. A fixed mixture needed 2.221 reads for all four observed limits. The primary also required one small proposal per request. Its lower F1 change against exhaustive reading was −0.921 points, close to the −1 limit. It missed the checks on each separate panel. On AdversarialQA the fixed mixture won by 3.69 points. The result depends on the collection.

**The transfer test failed.** [The frozen one-read queue](evidence/SQUADSHIFTS.md) passed the quality checks on new Wikipedia and news and missed both difficult groups on Reddit and reviews. The best fixed option at one read won pooled by 0.23 F1 points. Even with the right source in the eight, the reader only paid for it on 522 of 1,190 difficult locator cases. Across all 36,419 requests the [fast schedule](results/release_shift_summary.csv) required two extra calls to correct its first observed mistake. It reduced synchronization from 192 rounds to 72 after correction.

[Sharing the budget](evidence/CAPACITY.md) spent **exactly 30,000 full calls on 30,000 questions** plus one proposal per question. Overall F1 reached 84.82, ahead of the best equal-work fixed mixture by 0.75 points [0.49, 0.97]. The queue retained 292 of 480 difficult sources, up from 258 in the previous independent study. Reallocating inside each resample put the lower overall change at −1.064 points against exhaustive reading. The limit was −1.000. The other three quality checks passed. The advantage reversed on adversarial questions.

[Changing the first and last decisions](evidence/ACCORD.md) reached **0.938 full reads per question**, with an upper estimate of 0.990. The answer gained 1.49 F1 points at equal work over a menu of 5,961 fixed choices on the original 30,000 questions. It lost 0.99 on AdversarialQA. Against the original eight-read reference it missed the overall and low-locator F1 uncertainty limits on the original pool. Changing only the vote about which purchased answer to keep lost 3.62 points on the 480 low-locator questions.

[Skipping 11,398 proposals](evidence/PLEDGE.md) added 502 full reads. The primary method improved on both earlier adaptive alternatives at the assumed cost of 5% of a full read per proposal, by less than 0.3% in either comparison. The saving against one is uncertain. Even perfect knowledge of which proposals to request cannot bring this class below 1.0424 full reads on the original questions. The decision to begin or continue reading must change.

[Connecting the question to the passage through attention](evidence/JUNCTION.md) raised word F1 from 67.13 for the earlier path reader to **68.21 for one exchange** at fixed paragraph. Joint equilibrium reached 67.82, losing 0.38 points [0.19, 0.58] in the matched comparison. On 2,560 separate calculations of the joint model, an unchanged word pair after two exchanges was still wrong 31 times relative to the direct solution. The local error bound made no false positive and was more expensive than solving directly.

[Solving a learned word equation](evidence/FEATHER.md) gained **0.91 F1 points [0.65, 1.17]** over training with one simultaneous update on 30,000 questions with the paragraph fixed. The difference on AdversarialQA was −0.34 [−1.07, 0.42]. The comparison uses one paired training seed. The passage memory still includes two token projections and the source words.

[Asking for one new quotation](evidence/DIVIDEND.md) cut mean full evaluations to **1.0424 versus 2.2704** for a fixed mixture meeting four sample quality thresholds. The four lower quality estimates passed on the pooled original questions, but the upper estimate for cost was 1.0931. The new reader saved only 1,002 evaluations against the earlier qualifying adaptive reader and needed 19,542 extra quotations. It lost 1.44 F1 points to fixed alternatives at equal work on AdversarialQA.

[Matching words and part boundaries](evidence/GUTEN-FIELD.md) sufficed for the exact location field in 4,323,000 parts across requests. Checking every fourth word still moved the winning passage in 102 of 3,000 cases. The new search took 0.255 seconds versus 5.374 for every word. Charging for the term lists and question preparation reduced that advantage to 1.30×. No label entered this numerical comparison.

[Finding every marked passage](evidence/FABLE.md) gave 52.02%, 82.42% and 92.20% complete recovery by story under nested caps of 200, 400 and 800 words. On 1,007 questions the mean gain over a learned direct optimizer was 0.18 points [−0.26, +0.67]. The search used 311,711 of 42,961,153 candidate displays and 8.88 ms versus 429.11 ms with identical results. Joint neural scoring took 316.80 seconds. It remains expensive to answer a new question.

[Temporarily ignoring common words](evidence/GLINT.md) reduced time for the 949 chapter lookups from 61.01 ms at full resolution to 28.25 ms. The reader used 41.12% of the description words. It got 858 right versus 861 at full resolution. The book-weighted loss was 0.06 points [−0.59, +0.46 for the change]. This passed the three local requirements on the familiar 15 books. Adding service setup reduced the ratio from 2.16 to 1.69. Against the fastest other qualifying service, the warm ratio was only 1.15.

[Compiling the complete chapter reader](evidence/GLIDE-FAST.md) preserved all 30,368 service decisions. Full order took 60.15 ms for 949 requests and adaptive order 33.55 ms, giving 1.793×. The full previous index, which got 23 fewer requests right, was faster at 18.28 ms. Even with fewer words, processing chapter matches cost 22.04 ms in a separate instrumented pass. Scoring the choices took another 6.97 ms.

[Giving completed descriptions the full model](evidence/GLIDE.md) fixed 13 net answers without more input. Changing the confidence threshold at each stage gave 94.70% chapter accuracy from 35.75% of the words, versus 89.21% for the best mixture of fixed limits and 94.18% for full reading. The revised service was 1.69× faster than full reading on this familiar test.

[Word locations and order](evidence/GLIMPSE.md) raised chapter accuracy from 53.35% to 68.05% at the first 24 words and from 92.86% to 94.18% at full length. Most of the short gain came from locations. The order advantage over the position model missed the confidence criterion. Stopping adaptively gave 93.54% versus the 91.22% fixed mixture at the same word budget. It consumed 52.57% of words and ran 1.44× faster than full reading with the same model.

[A two-stage reader](evidence/CONE.md) certified the same 949 numerical decisions in 1.14 ms versus 18.95 ms for the previous reader and 0.91 ms for a compiled approximation that disagreed twice. It read 15,392 bytes of record per chapter at most. It certified 1,898 additional random settings and abstained on 23,908 of 25,366 deliberately ambiguous settings. No wrong certification was observed.

[Adaptive intervals](evidence/BEND.md) certified the winner on 949 of 949 requests with a 16,896-byte record per chapter and 31.07% of fixed projections. The same record certified 99.918% of the attention range in total. For 75 requests a different chapter won inside an interval with the same winner at both endpoints. A faster matrix computation agreed on 947 requests without a guarantee. A known scoring rule can be solved more accurately than it predicts a person's intended chapter.

[A variable-attention chapter record](evidence/ORIENT.md) matched the full numerical winner in 949 of 949 comparisons, certifying 937 at 36.35% of the fixed projections. Its scoring step took 22.15 versus 102.89 milliseconds for the whole panel. Encoding the descriptions cost 49.79 seconds. Increasing attention strength from one to four reduced chapter identification from 54.04% to 29.55%.

[Predicting how a chapter will be described](evidence/VOICE.md) helped the direct writer. It reached 53.71% identification against the specialist's 46.59%. The gain of 7.13 points [4.11, 9.39] and change of −0.16 [−0.39, 0.09] on ordered overlap met the joint thresholds in a secondary comparison on 15 familiar books. Balancing all competing chapters reached 45.44%. Its validation gain disappeared. All earlier words survived in both writers, yet 62 chapters became harder to identify at larger widths with the direct writer.

[Forecasting the effect of adding one passage](evidence/DISTINCTION.md) raised ordered word overlap by 0.32 points [0.08, 0.55] over the specialist on 467 chapters. Identification changed by −0.43 [−3.49, 3.17], including +4.85 at 64 words and −5.58 at 256. Allowing fresh selections at each level gained 1.90 points over the nested version while deleting previously visible words in more than half the chapters at each step. A [faster calculation of training targets](evidence/SPLICE.md) took 15.12 ms against 33.25 for the fastest matched alternative on 57,950 checks. It does not run when a reader opens a chapter.

[Protecting half of an earlier summary](evidence/EMPHASIS.md) kept mean ordered word overlap within 0.09 points of the specialist. Identification improved 2.49 points [−1.22, 7.32], short of the four-point goal. Growing from 64 to 256 words helped 155 chapters and hurt 50. The equation retained slightly more ordered overlap than a direct sum while the simpler sum gave better lexical retrieval.

[Identifying a chapter from its description](evidence/PORTRAIT.md) reached **47.29%** across three widths versus 46.59% for the strongest earlier method. The paired interval includes zero. Letting a repeated clue retain 35% of its previous value reached 51.55% in a secondary comparison. The older writer still led on ordered word overlap at every width. The new views preserved every earlier word, yet the match score fell on 66 of 467 chapters between 64 and 256 words.

[The field-scale test](evidence/STRIDE.md) checked **68.7 billion sites** with a maximum absolute error bound of $1.093\times10^{-11}$. Regenerating fine data retained accuracy. Interpolating the same coarse values gave 0.339 RMS error. On a much larger implicit path with variable links the reader used 93.38 values on average to reach $10^{-12}$. With fixed links and much slower decay, the exact minimum at the midpoint reached **57,946,452 values**. We found a reader that attained the minimum across all 512 bounded-input tests. This answers a numerical access question. The language model still has to construct the coefficients and determine where to look.

[Changing how much the first locator counts](evidence/RESCUE.md) improved hard-question outcomes. One secondary rule passed the pooled quality checks with **1.0758 reads versus 2.2704** for the best eligible mixture of 5,508 fixed choices. This is exploratory. The primary at 1.0884 passed all four sample means and missed the uncertainty checks. Neither achieved one read, and both lost to the fixed comparison at equal work on adversarial questions.

[With stronger word rankings](evidence/SCOUT.md), two secondary choices averaged **0.961 and 0.988 reads** and met all four mean limits on 30,000 original questions. Both missed the uncertainty checks. The main field model used 1.0565 and gained 0.995 F1 points at equal work on this sample, yet lost 3.315 against eight reads on the 480 low-locator cases. Giving fixed readers the same new features cut their four-mean minimum from 3.811 to 2.465. Their new minimum on AdversarialQA was just 0.878.

[Matching question words to paragraph positions](evidence/GATHER.md) lifted the probability of choosing the right address first from **87.95% to 89.46%** on SQuAD and from **58.93% to 61.50%** on AdversarialQA. With a single full read, answer F1 improved by 1.10 and 0.88 points. Adding proximity to independent matches improved probability error. Its extra answer gain was uncertain. On the 153 SQuAD hard questions the strongest individual word matches alone located 48 true paragraphs. The combined gradient model found 18 and the earlier lexical model found none.

[Buying exactly one reply at a predicted address](evidence/IRIS.md) gained **0.65 F1 points [0.44, 0.85]** on SQuAD against the strongest mixture of 225 fixed choices near 120 tokens. The other adaptive width forecasts were competitive. On adversarial questions this advantage over fixed choices disappeared. On 153 difficult SQuAD questions the field scored 13.28 F1, a full read of the same selected paragraph scored 12.68 and checking all eight scored 42.26. Finding the right paragraph remains critical.

[Predicting how much context the answer needs](evidence/MARGIN.md) lowered the verifier bill from 171.38 to 119.15 tokens when the correct passage was supplied. Answer F1 fell from 91.06 to 90.20 on 2,978 design questions. At the same average cost this was **1.27 points above** the best fixed mixture. Uncertain margins reduced squared forecast error slightly relative to fixed margins. In a larger tree model the ordering reversed. The test excluded finding the right address and executing a live reader.

[Testing the overlap of possible quotations](evidence/HALO.md) reduced the observed cost of leaving a quarter of the opening answers unchanged from 1.022 to 0.846 F1 points on 3,072 design questions. The difference was uncertain. Over nine tenths of the lost credit came when both readers selected the correct paragraph. At 40% even hindsight over five available phrases lost 2.68 points. The compact field covered 31.46 million possible intervals at each of three temperatures in 106 ms on a simulated million-position input.

[Changing the words of the first answer](evidence/DICE.md) across all 12,988,812 legal phrases in the opening paragraphs improved the result by only 0.025 points at the 40% cut. The loss of 2.946 F1 points still exceeded the one-point limit. A six-coordinate field certified 3,065 of 3,072 exact numerical choices. With seven fallbacks this took 81.92 ms against 219.37 for direct certification, a 2.68× improvement on that calculation. Including the same probabilities in both reduced this to 1.98×. Neither timing includes the networks.

[Locally resolving the near ties](evidence/DUEL.md) recovered all the same choices, including the one-unit cases the original bound could not certify. On a simulated million-position table just two contenders remained after the first scans and reading 1,290 local entries sufficed. At maximum phrase length 512, using six coordinates instead of three reduced the exact workload from 27,316 contenders to two. At length 30 on real paragraphs the primary rule took 148.82 ms. The earlier field with full fallback took 138.60 ms and the best direct comparison 255.23 ms, including probability preparation.

[Testing whether new evidence can win](evidence/OVERTAKE.md) reached **1.638** paid observations with the four lower quality limits passing on the pooled original questions, SQuAD development and AdversarialQA. The latter two costs were 1.950 and 4.363. An exploratory word-count model passed on the first two, needing just **1.392** on the original 30,000. The least expensive fixed mixture for adversarial questions cost only 1.346. [Testing all 1,908 fixed entries](evidence/YARDSTICK.md) lowered the fixed minimum to 3.811 on the original three, 2.612 on SQuAD development and 1.216 on adversarial questions. The lexical reader retained a **2.74× advantage in paid reads** with **+1.521 F1 points at equal work** on the first three together. The latter advantage vanished on development and reversed on adversarial questions.

[Predicting the benefit of later opportunities](evidence/SNELL.md) improved a score averaged over all prices, yet 19 of 22 methods needed the exhaustive fallback to pass the quality screen on the design set. A simpler current-error rule used 2.67 reads and missed on hard questions after accounting for uncertainty. A trained rule sometimes stopped even when the next passage was free. A [balance equation for the remaining loss](evidence/RESERVE.md) fixed this endpoint. At the selected price the primary rule needed 5.52 reads and missed the uncertainty threshold. The current-error control passed the quality checks at 2.85 reads but lost to a fixed-count lottery for average F1.

[Combining evidence from successive reads](evidence/FUSION.md) gave a close forecast after two observations. It predicted that the winning passage would still be unread 9.60% of the time, versus 9.43% observed. The primary reader used 1.961 full passages. Pricing the first read separately cut the exploratory cost to 1.462 while passing four pooled averages, but one collection failed. At 0.995 reads the loss on hard questions was 31.37 F1 points.

## Can we predict the final answer earlier?

On [1,006 calibration questions](evidence/VELOCITY.md), the change from layer 24 to 28 helped estimate the final scores. The current state alone and the change predictor matched the model's final letter in exactly the same number of cases, 980. At layer 32 the counts were 987 and 989. Across 72 sessions on one training story the device followed every predicted stopping decision. These tests establish numerical compatibility with the recorded model. They do not grade its answers against a human or establish speed on a new story.

## What happened when we changed all 36 layers?

[Identical stored attention heads](evidence/MATCH-DRIFT.md) gave different scores when padding shifted the question inside the calculation. One grouping changed one of 18 answers. Giving the question fixed physical positions made every score identical across three groupings at both tested precisions on the first diagnostic story. Preserving the calculation across different layouts does not certify the answer.

[Planning cache boundaries before answering](evidence/STABLE.md) reduced processed prompt tokens by 30.29% against a fixed 512-token grid in 684 four-view sessions. Charging 64 token units per block gave an 18.01% saving over a grid tuned independently per session. A scheme allowed to change how it processes shared inputs has a lower bill. This comparison counts work on the original token sequences.

The first [complete-story pilot](evidence/FOLIO.md) made 1,254 calls with 19 methods on four training stories. The full language model answered 44 of 66 questions correctly. A four-bit cache kept all 66 decisions, using an average 290 MB per story versus 1,031 MB. The 32 MB derivative fit got 29 correct and took 27.01 seconds to answer the questions against 40.67 for the native full cache. Writing the two memories took 314.95 and 118.96 seconds, respectively. Their combined times were 341.96 and 159.63. The fitted memory would have needed about 237 similar questions per story just to break even on time.

Increasing the fitted budget from 96 to 192 to 384 internal positions per head produced 28, 29 and 36 correct answers. A simple peak selector got 30, 34 and 37. A lower error on attention derivatives did not reliably improve the chosen letter. The no-story model answered 32 correctly. The pilot informs method choice. It cannot establish an effect on an unseen story.

A [43-reader follow-up](evidence/MATCH.md) used the same 66 questions. Preparing the forecast and allocating space from a single reading reduced the cost of writing four compact memories to 135.46 seconds. They answered 39 correctly with an average of 34.36 MB per story. Including 28.24 seconds for questions, the bill remained above the full cache's 159.59 seconds. Reducing the work on new words doubled ready speed for several alternatives. None in that group got more than 34 right. We have yet to demonstrate that speed at the same accuracy.

## When does a more accurate solve lose a useful statistic?

The [four-story test of bounded values](evidence/BARY-TRIAL.md) kept all 28.3 million checked coordinates within their source ranges. At the same retained positions the one-step method scored 33 of 66, the original values scored 41 and the full model scored 44. Its ready-time ratio was 1.45× and its memory ratio 31.10×. At this workload writing and reading together cost 371.04 versus 173.17 seconds for the original.

In the [new moment model](evidence/BARY.md), a single step preserved a weighted sum of attention and content. Over 576 synthetic cases, using 64 smaller steps instead left 36.5% of the original mismatch. A modified update preserved the sums at all tested resolutions. It lowered calibration loss, but error on new random queries increased from 0.412 to 0.425 after sixteen steps with a fixed floor. The distinction between fitting the example queries and anticipating new ones persists even after solving the conservation problem.

## How faithfully can we transport a memory to new queries?

[Corrected GPU results](evidence/ORBIT.md) cover 25,344 measured first-layer responses across 66 questions on four training stories. We sampled story tokens and rotated their internal queries to likely future positions. Fitting responses there cut relative error from 24.51% to 8.04%. Two nearby samples reached 7.95%. Changing both sides of the dot product let us remove the explicit log-weight mask with 0.27% extra error versus 2.92% for a key-only shift with fixed values. The new method needs slightly more space at this length. This trial gave no answer grades or service timings. We withdrew the original CPU figures after a [precision audit](evidence/ANGLES.md) found that low-precision rotation collapsed adjacent positions.

We [derived the best response](evidence/SEAM.md) to a worst-case mixture of stored evidence and new words. For an average over every possible mixture share, a closed-form fit needs one regression row per internal query. [Testing it with the same keys](evidence/SEAM-FIRST.md) improved mean squared error under that assumption from 0.001854 to 0.001846. Actual output error on new question positions rose from 8.00% to 8.25%. The ideal distribution of future questions remains unknown.

The [cost of unequal head sizes](evidence/GROUPS.md) can be large. For one published configuration, combining all eight heads into one rectangular attention call per layer would increase the tensor payload from 32.10 to 103.56 MB. An exact grouping brings it down to 33.15 MB with 120 calls across the model. This is a hardware tradeoff to measure.

## Could a perfect memory halve the arithmetic?

[No, for the current model and this collection](evidence/PREFIX.md). On 86 stories with 1,552 requests, even a free replacement for every prefix interaction could improve dense multiply-add counts by at most 1.5311×. Keeping 216 positions reduces the ceiling to 1.5048×. That leaves three routes toward a larger gain. Change the work on new words, test genuinely longer stories or measure a separate benefit from reduced data movement. The [reader design](FOLIO.md) reuses the full prefix in its main control.

## What did a faster book-wide comparison achieve?

In [140,616 live retrievals](evidence/SPECTRUM.md), a heat equation and a stored mean and covariance reproduced the full normalization in 0.500 ms instead of 5.192. The comparison used the same 128 shortlisted paragraphs on both sides. A sparse search that skipped normalization took 0.248 ms and found all required evidence on 634 of 1,953 questions. The new comparison found 646, and the strongest previous learned scorer found 691.

An audit allowed us to score just 43.87 of the 128 paragraphs on average. It preserved 1,925 of 1,953 ordered eights. Despite this saving, the total warm request rose from 0.500 to 0.555 ms. The high-accuracy reader still completed only five of 509 four-source questions at eight. The best candidates need to include complementary clues and survive the final ranking.

## Can we turn resolution into reliable semantic zoom?

We gave Qwen3 4B the correct source addresses on [464 four-source questions](evidence/CUBE.md). Across all 7,424 fresh model calls, average F1 rose from 13.25 with one passage to 30.16 with all four. But **408 questions** suffered at least one drop as evidence was added. On 156 even the best order from empty to full had a decline. Allowing an ideal reader to choose the first passage freely reduced that number to [44](results/cube_test_reversals.csv).

We [bounded the largest possible loss](evidence/DAMAGE.md) in word-overlap F1 from replacing an answer, without the reference. On 1,366 searches the zero-loss display improved 28 answers and harmed none. Always replacing improved 435 and harmed 402 against the first answer. A vote by agreement among all three replies raised mean F1 to 32.30 from 30.66 for the latest. On the separate four-source paths the same vote lost 2.70 points against the latest. These are exploratory replays.

Learning [which reply to show](evidence/JURY.md) on the other 18 books let us improve on always updating by 2.79 F1 points [1.26, 4.16] on search and 0.94 [0.05, 1.81] with supplied evidence. These 95% limits adjust for twelve contrasts, conditional on the fitted predictions. Requiring five points of predicted improvement to switch reduced the share of search questions with any decline from 47.07% to 4.98%. It also raised estimated contradiction from 29.57% to 31.24%. The procedure has no per-answer truth guarantee and uses every generation call.

[Asking for a second answer selectively](evidence/SURPLUS.md) used 2,469 of 4,098 possible Qwen calls in replay. Mean generation time fell from 14.48 to 5.54 seconds with 0.86 points lower search F1. That loss could exceed a point on new books. At equal time, adaptive selection beat the best mix of fixed schedules with the same answer scorer by 0.65 points [0.14, 1.37]. Against the cheapest such mix within a point of buying every view the speed ratio was 1.49×. A simpler decision after the first answer did equally well. Given four true passages, reading them together immediately cost 3.58 seconds for 30.16 F1, ahead of the staged rule at 4.92 for 29.86. Real service overhead remains to be charged.

[The stopping proof](evidence/PAUSE.md) explains why a conservative reader can be inexpensive. For a four-word answer, the least possible worst loss of any change to the bag of words is 11.11 points. A ten-point limit therefore rules out every change. At zero loss the rule stopped after 1.04 of three calls on average. A direct first-non-abstention policy reached the same score and cost. The guarantee measures word overlap and can miss a reversal of who did what.

At 60% of the full token allowance, predicting changes in answer F1 and integrating them gave **26.84 F1 in 1,067 model seconds**. Direct grade prediction got 28.30 in 1,066. With the answer key the upper limit was 44.98. Only 0.063% of squared edge error came from disagreeing paths. The main obstacle was consistent predictions of the wrong change.

Even a perfect gradient at [65,537 settings](evidence/PROBES.md) with all passage probabilities equal can miss two independent effects. Four well-placed locations recovered all the measured grades. This gives a way to ask a better set of mathematical questions about the reader. It requires a reliable source of derivatives and does not encode the words of the answers.

When we [searched the rest of each novel](evidence/RECIPROCAL.md), 512 candidate locations were enough for all four required paragraphs in 390 of 480 gradeable four-source cases, versus 269 in the original pool. The reader used eight leading passages to forecast likely partners anywhere in the eligible text, in both directions. A single addition of incoming support got 394. The gradient solution matched the old overall completion at [275 of 512 places](evidence/BREADTH.md), while a simpler addition did it at 271. At 32 the field completed just 44 of 480. It cost more to make those predictions, and the earlier neural reviewer still gave the best 4,096-word display in this comparison.

With [one shared budget](evidence/EXTENT.md), the first match to all four old 512-level quality measures came at 247 candidates per question. A simpler adaptive rule took 240. The best single fixed mixture needed 265.91. At a mean of 256 the field completed 42 additional four-source cases but lost eight one-source successes relative to the same fixed list. Shortening a list does not count as a timed saving.

[Changing the ranking and guaranteeing 96 places](evidence/FLOCK.md) brought single-source successes back to 447 of 459 at a mean of 256, against 450 previously at 512. The 32-candidate field recovered all four sources on just 49 requests whether or not it kept a history. A protected version reached five observed quality rates within one point at 229 places, but needed 389 to match all five without that allowance. The best common fixed mixture against the original four criteria has no guarantee on this fifth measure.

**A new test of counting evidence.** The [larger reader](evidence/TALLY.md) improved exact F1 on 1,959 expanded MultiSpanQA validation questions from 67.21 to **71.45**. Giving an extra count classifier influence at inference improved by 1.42 [0.50, 2.40] points against refitting the location-only decision, with the same neural weights. At fixed depth a closer view added 349 names without moving earlier quotations. Just 133 of those additions were correct. On 653 multi-answer cases the released specialist still won 74.90 to 70.20. The leaderboard uses another split.

[Choosing the depth per question](evidence/RUNGS.md) reached 61.05 at 49.95% of the full token-layer work. Against the best fixed mixture it gained 7.67 [5.67, 9.48] points. A simpler estimate of the next read's immediate benefit tied. Three quarters of the work scored 70.70. These costs come from replay, with all decisions fixed before grading. We have no equivalent twofold service speed measurement.

[A complete small reader followed by a large reader when needed](evidence/GRAFT.md) reached **70.23** at 49.99% of the larger model's arithmetic, versus 61.05 at 49.76% for the depth rule. The best common mixture scored 68.65. The new model missed the one-point retention target, and directly predicting the signed benefit scored 70.49. The 594 purchases bought 84 extra hits net of losses at the central price. Another 81 were still available on skipped requests. Adjusting the value of the second opinion improved its aggregate forecast but did little for ranking.

A [shared calculation for repeated quotations](evidence/RELAY.md) returned all 1,573,376 distinct names in a repeated 2,048-word passage in 3.94 seconds. For the large reader on 1,959 stored requests, deciding three views went from 7.84 to 0.50 seconds when the forecast was fixed. Retaining the full table needed 1.77 seconds. Every displayed address agreed. These times exclude model inference.

[Training a student on unlikely count classes](evidence/PUPIL.md) lowered worst conditional divergence from 4.004 to 2.961 nats and improved agreement with the large teacher on hypothetical displays by 3.22 points [1.89, 4.65]. The protected model reached 67.22 F1 on ordinary questions. In the [live three-view service](evidence/CLERK.md), discounted purchasing at half the arithmetic scored 70.15 in 20.46 seconds, compared with 71.45 in 36.23 seconds. Predicting signed improvement reached 70.4506 in 20.50 seconds. Against the fastest other model within one point on this panel it gained 1.23×. Only running both readers on everything passed the one-point lower-bound test against the large reader. That took 51.73 seconds.

[After speeding up the shared calculation](evidence/RELAY.md#what-happened-when-we-ran-the-full-service), every purchase, quoted name and position agreed with the earlier service on all three repetitions. The full reader improved to 28.69 seconds. The signed rule took 20.45 seconds and its nearest qualifying competitor 24.09, so the advantage shrank to **1.18×**. In each of the three runs the first neural pass plus prioritization already exceeded the 12.05-second target for twofold speed. The initial observation has to get cheaper.

On the [expanded MultiSpanQA validation set](evidence/ENUMERATION.md), 1,959 questions produced 2,102 distinct answers on short screens and 2,340 on long screens, counting separately for each question. **Every earlier name and address stayed fixed.** The 238 additions contained 107 correct names and 131 extras. Computing the probability of a normalized name helped by 0.78 points against using just its strongest interval. Assuming independence across different occurrences still made exactly the same choices as the full recurrence.

The primary reader scored 67.21 F1, versus 55.15 for the released system. Among 653 questions with multiple answers the result reversed to 66.84 versus 74.90. A diagnostic with the true yes-or-no answer to “Does the document contain any answer?” raised the primary reader to 73.50. Knowing the exact count gave 73.92. Neither diagnostic is available to a real reader.

We [sent 392 questions for another read](evidence/REFERRAL.md). Of these, 363 required lists. The small reader already scored 79.16 on those 363. The specialist added 1.20 points. On the 290 list questions we skipped, the specialist would have added 24.18. Distinguishing an easy list from a valuable second read proved much harder than recognizing the question type. The combined score rose only 0.44 points and fell 0.05 on new source texts. This released specialist may have seen public validation. We [verified how the order of the file can affect ties](REFERRAL-TIES.md).

In a [second study with only locally trained readers](evidence/REVISION.md), we computed the benefit of revision over a continuous range of display prices. We used 48.78% of three readers' combined token count and obtained 66.75 integrated F1. The endpoint reader alone scored 67.21 using one third. Our priority score tracked which answers would change, but its correlation with real benefit was −0.042. The greatest shortfall was withdrawing names which were more often correct than the combined model believed.

[Four count classes](evidence/CENSUS.md) let us change beliefs about how many intervals exist without revisiting the original word scores. On 1,574 training-reserve questions a smaller table preserved all 25,184 tested address decisions. A [comparison with neighboring addresses](evidence/CHORD.md) made two more million-position experiments feasible. In the case with a disturbance in the middle, it considered 500,003 candidates for first place and evaluated 2,000,000 different pairs across the whole search. Only the six-peak example of eight synthetic fields gave a smaller payload than the original two numerical channels. A separate concave example still forces quadratic work.

[Fixing the forecast before the search](evidence/CROWN.md) removes that quadratic obstacle for the count model. The resulting method reached a million positions even on the concave example. Its first-place computation could be skipped for 96.15% of the tested real forecasts. The older address menu is still attractive for repeated changes. It used just 248 more rows and needs no fallback. Two synthetic first-place discrepancies exposed a numerical precision problem. A separate exact interval check corrected both.

[Restricting a two-dimensional answer grid](evidence/DIAGONAL.md) cut the cost of 192 fresh queries from 72.91 to 38.55 seconds with no answer changes. The optimized direct alternative needed 39.79. All 23,508 decisions in the larger comparison against the original implementation agreed at their character addresses. A [different quotation service](evidence/LATCH.md) answered all 30.84 million changes of price in 92.35 ms with the supported price range and a previously scored source. Two checks and direct calculation for the difficult rows took 92.56 ms.

In the [question-direction test](evidence/FANS.md), every compact score could increase with resolution and yet a paragraph could temporarily leave the winning list. This happened on 58 of 100 questions in a diagnostic. In 1,953 timed searches, grouping directions reduced computation to 1.917 seconds and recovered 99.43% of original addresses. A direct scan took 15.435 seconds and a strong full-direction shortlist took 1.984. The clock starts with a query matrix. Both the original reader and our chosen method completed only one of 509 four-source questions at eight addresses.

[The way we measure the gradient](evidence/PROBES.md) can make information mathematically inaccessible. For a four-paragraph answer, giving all paragraphs equal probability at every resolution misses two independent interactions, even with exact gradients and infinitely many depths. One off-diagonal observation in a four-point design suffices to restore all sixteen scores given the empty score. This result is about **scores**. It cannot be used to reconstruct a book from the evaluation of one answer.

## How much work can scheduling save if earlier evidence must stay?

On [509 four-source questions](evidence/ROOTED.md) at 32 paragraphs, an automatic mixture completed 36, a reader given perfect feedback on the first three paragraphs completed 40, and an unrestricted original reader completed 45. The 512 candidates already excluded at least one source for 230 questions. Better judgments about the leaders cannot recover passages that never entered the pool.

We then used [real secondary model responses](evidence/CARRY.md). With at most one, two and four extra paragraphs at depths 8, 16 and 32 we could keep every paragraph the three reviews would have selected. Under a one-half continuation probability at each step, the expected review bill fell to 25.53% of buying all three, while final words increased by 8.54%. A simpler adaptive rule cost 26.99% of full review.

[Pricing both together](evidence/TARIFF.md) improved on the best fixed review dates by 38.09 units per question when a word and a review token each cost one unit. Charging the mandatory words left only a 1.014× ratio. Across all nonnegative word prices an independent calculation caps the possible improvement over the simple adaptive rule at 1.127× for these responses and assumptions. This is a limit on the defined schedule, without cross-request sharing. It places no such limit on improvements to the initial representation.

## What happened when we replaced both encoders?

In [175,770 timed retrievals](evidence/RAPID.md), a small model with relative word features met the original 4.82 ms speed target. At 3.09 ms it found all marked paragraphs for 623 of 1,953 requests. The original 128-passage shortlist took 9.86 ms and completed 618. The 3.19× speed ratio has an adjusted interval from 2.88 to 3.53. The quality interval extends below the permitted one-point loss. A faster model using static word vectors completed 620 at 2.76 ms. A trained original reader with the same proposals completed 663.

The adaptive rule selected on development books took 2.81 ms. It completed 616 and lost 1.14 hit points against the new fixed reader. Even the cheaper static reader achieved a better point estimate on both quality measures. In four-source questions the new fixed reader found a relevant paragraph among its first three on 420 of 509 requests. It found **all four in eight** only three times. This is the main reason the next test [supplies the locations](CUBE.md) before asking which inputs a reader can safely omit.

## Can we predict which of 512 deeper checks to buy?

On a [separate run](evidence/RIVER.md) the adaptive reader used 5.17 checks and completed 658 requests in 2.98 ms each. A full local comparison completed 659 in 7.58 ms. Against the 128-passage original the adjusted time ratio cleared two and completion passed the one-point criterion. Hit rate still failed that criterion. A simpler positional method with 256 proposals completed 658 at 2.03 ms. The slower method gained 19 and lost 19 against it.

The cheapest direct model to reach the original reference tolerance in point estimates needed 1.85 ms. This moves the twofold goal to about **0.92 ms** on this machine. The adaptive reader already needed 2.17 ms for the first ranking and purchase decision. The [stopping theorem](THEORY.md#491-a-stopping-bound-valid-even-for-adaptive-inspections) requires that the new readings stay unbiased after conditioning. The real scores show substantial drift. This precludes using it as a general guarantee of answer quality.

## Three tests that distinguish the field from the reader

* [Precision](evidence/GAUGE.md). On 1,953 requests the packed full scorer from a released retrieval package completed 464 sets of evidence. A transformation that preserves **every exact ranking** made this 626, the number recovered by a direct floating-point comparison. The adaptive version improved from 454 to 618. A shortlist of 64 followed by direct scoring reached 624. All these systems completed just one of 509 four-source questions at eight passages.
* [Representation](evidence/ROLES.md). Treating passages as candidates for distinct parts of a question reduced the conditional loss of the correct set on 17 of 19 books. The evolving decision raised complete evidence from 37.67% to 37.91%, with no clear advantage over fixed ordering. Of 480 eligible four-source requests, 211 had an incomplete shortlist, 19 could not fit in the budget and 238 had a feasible combination that the reader missed. It completed 12.
* [Adaptive reading](evidence/INFLUENCE.md). At 64 pair checks a local update on the student model reached 41.72% complete. Passing the new scores along paths in a word graph gave 40.88%, below the 43.17% contextual reference with 96 checks. On four-source questions, propagation gained five and lost five relative to the plain reader. These are whole-paragraph budgets of 1,024 words. They are distinct from the fixed depth of eight and the separate, smaller set of generated answers.

[Testing the same numerical correction on ArguAna](evidence/ARGUMENT.md) raised top-five agreement with direct scoring from 95.41% to 99.96% in the full search and from 92.86% to 96.60% in the adaptive search. Each query also had a verbatim copy in the collection. After removing it, the full search matched the direct count of 724 hits in 1,406 requests. The adaptive reader had 711, gaining six and losing 19. High numerical agreement can coexist with a measurable loss in relevant results.

[Reviewing the rest of the 512 passages](evidence/SCATTER.md) gave a useful limit. At the price of 64 checks, adaptive purchasing selected 17.11% of pairs and spent 17.18% of the exhaustive token bill. It found 741 of the 742 complete sets found by exhaustive inspection with that reader. A simpler two-stage rule found exactly the same 741. The earlier local score recovered 751. The 256-node numerical reference selected exactly the same 51,377 optional purchases as the five-node calculation in an audit of 640 requests. The main obstacle was choosing the final sources. Among 250 four-source questions with a feasible combination, even the fully informed scorer assembled just 11.

[Testing the equation at a million candidates](evidence/STRIPS.md) isolated a genuine numerical limit. Five samples found all 772 reference purchases in a 20-request book check but lost nearly the entire inspection value on a synthetic population of similar candidates. Sampling more finely near the endpoints recovered the independent totals within $4.6\times10^{-7}$ in 0.070 to 0.983 seconds across three million-site cases. No end-to-end inference claim follows.

A [stronger resolution theorem](evidence/SHORE.md) bounds the sum of absolute errors. For a fixed tolerance and the bounded maximum model, the worst-case number of positive sampling depths chosen before seeing the site probabilities grows logarithmically in list size. At a million identical candidates 99 carefully placed points recovered the analytic total within $3.2\times10^{-13}$. Using the same count of ordinary Gaussian points missed almost everything. The largest scalar check evaluated the closed formula at $2^{50}$ candidates. It did not build that vector.

The [full million-entry check](evidence/SHORE.md#what-happens-when-we-actually-write-every-price) exposed a numerical failure even at the right theoretical resolution. On a skewed example ordinary arithmetic missed the target of $10^{-11}$ with error $1.20\times10^{-11}$. Preserving the residuals reduced it to $1.30\times10^{-13}$ and raised the time from 0.176 to 0.409 seconds.

[Remembering the subjects of earlier questions](evidence/SUBJECTS.md) gained ten complete answers and lost sixteen relative to the original 64-check reader. A deliberately privileged evaluator with the correct subject reached 824 complete instead of 751. Of the 250 feasible four-source cases, however, **218 remained impossible** even with the best budget split if the reader preserved the order within the matching and nonmatching passages. The [inverse calculation](THEORY.md#464-how-far-an-oracle-can-get-with-one-extra-bit-per-passage) covers any interleaving that preserves those orders.

## Did the equation retain what distinguished one book from another?

In the [new attention experiment](evidence/TANGENTS.md) we applied the same 847 question-token queries to both *Alice* and *Oz*. At 399,360 bytes per book, using the rate of change of the attention response to learn the keys reduced ordinary relative error from 7.30% to **6.64%**. The error in the **difference between books** fell from 11.82% to **10.94%**. At twice the query strength, the two improvements were 18.83% to 17.00% and 23.07% to 21.34%. All four adjusted intervals favored derivative training. Both models support direct evaluation after training.

On [10,000 fresh token vectors per book](evidence/TANGENTS.md#what-did-a-second-read-cost) the ready 128-entry derivative reader ran 197× and 272× as fast as the original arrays. At this scale it still lost on time after charging all the fitting work. Projected break-even was 79,855 and 70,972 positions. Directly fitted compact alternatives were roughly as fast once prepared. No question encoding or generation was included.

There is also a [finite exact result](THEORY.md#407-a-finite-set-of-observations-can-be-matched-exactly). Given a list of queries, at most four weighted entries per query suffice to retain the response, normalization and both strength derivatives in exact arithmetic. We did this for 32 probes per head. The price was **30.28% error on unseen ordinary questions**, measured on the response. A larger grid cannot repair that gap. The storage comparison covers one virtual attention layer. It does not imply the same reduction for a novel or its words.

## Did the derivative result survive a stronger control?

[On four new books](evidence/RAYS.md), at ordinary strength the derivative fit reduced attention response error from 7.14% to **5.62%**. At double strength it raised error from 13.42% to **14.45%**. The strong direct control spent its extra teacher reads on more directions. A single derivative variant scored 4.55% and 14.76% in the two regimes, meeting both numerical thresholds in a diagnostic comparison. We had chosen the other rule before seeing those results.

We evaluated 492.4 billion combinations of head, question token, book position and strength. Choosing a title by normalized attention mass returned the same title for every question, even with full keys. That gave 77 correct out of 406. The nearest paragraph by hidden-state cosine identified the right title **390 times**. A good approximation of this particular mass cannot solve the title problem.

## Can the equation return a source address?

Yes. Give every passage a variable in the attention potential. The derivative with respect to that variable equals the passage's exact attention mass. On [four other novels](evidence/BEARINGS.md), ranking by the original last-layer mass found a marked passage in the first three on just **8 of 406 questions**. Comparing tokens through the same value projection on both sides found **322**. An earlier trained reranker found **368**. The first two share one encoder. The way the question addresses the memory changed.

At eight passages the value-based rule recovered all required paragraphs on 34.48% of requests, versus 33.25% for a hidden-state maximum and 40.15% for the trained reranker. The first two were statistically hard to distinguish, and the amounts of text differed substantially. On the 105 hardest questions, the value rule recovered all four sources in eight passages **once**.

## Can we discard the original token vectors?

[Within 399,360 bytes per book](evidence/COMPASS.md) we retained 68.13% of the original top eight addresses on average. A single fitted vector per passage retained 20.97%, and a maximum plus a correction retained 55.30%. We wanted 80%. With the shared dictionary included once, the four records used **15.75 times less storage than the four V arrays**. This compares one retrieval operation. The original wording and query encoder are separate costs.

There was a direct conflict between numerical and semantic quality. The selected fit reached 18.38% centered error, below our 20% target, and displayed all the marked sources in eight passages for 123 of 406 questions. A separate correction using the slope and average curvature had higher error at 28.79% yet completed **139** questions, versus **140** using the full V arrays. This motivated a test of the words people ask for.

## How much did the missing words matter?

We [gave every WordPiece eight different contexts](evidence/CARRIERS.md) in other books and adjusted the fit toward high-scoring passages. Matching only the dictionary at the new settings added 3.85 points of address retention. Together the changes brought the number of complete sets back to **139 of 406**. Compared with 140 on the original reader that is eight gains and nine losses. The new record had 23.32% centered error and kept 70.57% of the first eight addresses. Neither target was reached. It still found all four sources just once in 105 attempts.

## Can lower precision keep more of what matters?

The [size-aware fit](evidence/WIDTHS.md) chose four bits per coordinate, keeping 160 to 232 coordinates per paragraph in place of 40 to 56. It also corrected the mean error after rounding. At **15.75× less storage than the four V arrays**, including the shared table, the reader reached **13.75% error and 80.70% address retention**. Both met their point targets. The two readers each completed 140 questions. Six gained complete evidence and six lost it. The adjusted interval of −2.22 to +2.22 points does not yet rule out a loss greater than a point.


## Does this transfer to much longer novels?

Across [16 editions of 15 works](evidence/SHELVES.md), the compact records plus shared dictionary used **41.54 MB** in place of **4.40 GB** of document vectors. Source text and the common question encoder are separate. At three bytes per retained position for each book, the reader had 13.68% centered error and kept 80.23% of the first eight addresses. The adjusted lower limit for retention was 79.35%.

The original found complete evidence on 451 of 1,547 requests, the compact reader on 452 and a trained reranker on **547**. Fourteen requests gained all the evidence and thirteen lost it. With the two editions of the same story grouped, the adjusted interval for the difference between the compact and original readers was −1.06 to +0.81 points. That misses the one-point tolerance. On the 404 questions needing four sources the compact rule found all four just once. The [next test](evidence/VERTICES.md) used the stronger late-interaction model as the reference.

## Can we safely skip most of the full passage calculations?

[On the four earlier books](evidence/WATER.md), a weighted mean and four strong matches per question term reduced the number of fully scored candidate passages from 886,946 to **12,165**. The answers matched an exhaustive scan on all 406 contextual questions. We still had to inspect a small record for every paragraph. After optimizing the full scan too, the most selective method was 1.17× faster in a pilot covering two question representations. A looser test was 1.60× faster. Counting vocabulary lookup and correction reduced that advantage to **1.07×**. The pilot used saved query vectors or codes. The [raw-question test](STREAM-CLOCK.md) includes tokenization and the encoder.

On [the larger volumes](evidence/WATER.md#does-the-numerical-result-transfer-to-16-larger-editions) the same method fully opened **57,563 of 8,325,122** contextual passage candidates. All 3,094 searches across both input modes matched the exhaustive top eight in order. A bound for the underlying real expression on the finite inputs certified all 3,094 sets and 3,090 orders. This is a guarantee about the compact function. It still missed necessary evidence.

On [two live passes through the 1,547 questions](evidence/WATER.md#what-changes-when-a-reader-types-a-question), scanning in blocks took 32.16 seconds. Opening 5.98% of the passages took 28.51 seconds, faster than opening 0.69% under a tighter test. The winning rule improved selection alone by 2.22× and total retrieval by **1.13×**. Input encoding and constructing the comparison table consumed 25.54 seconds. All three kept identical scores and addresses. A different score using just the shared question-word table took 16.20 seconds and completed 445 questions instead of 452.

## Can we preserve the stronger model and spend less at high resolution?

[With a stronger token model](evidence/VERTICES.md), increasing the book record from three to twelve bytes per position raised top-eight retention from **71.70% to 81.39%**. The latter record occupied 70.87 MB, against 1,038.97 MB for half-precision document vectors. It met both numerical goals even after adjusting for uncertainty across works. Complete evidence at eight fell from 626 to 615 of 1,953. The adjusted lower limit for this difference on new works was −1.51 points. At three bytes, using derivatives instead of just equally many observed scores gained 1.37 points of overlap averaged by work. Each method found exactly 579 complete sets. The reference itself solved just one of 509 four-source questions at eight.

[Opening the finer memory on demand](evidence/LAST.md) recovered the exact lists of three, eight and 32 together on **1,855 of 1,953** questions. For eight, the reader opened an average of 42.76 passages in full. An optimized fixed mixture could match its success at 35.45. At 32 even knowledge of the last winner could save at most a factor of 1.97 under this particular ordering and success level. We need to change the order, skip over candidates or inspect parts of a passage.

The [fresh comparison of 20 readers](evidence/LAST.md#what-happened-on-actual-requests) timed 78,120 calls from the raw question to eight complete passages. The adaptive original-vector reader took 10.49 ms and the compact one 10.26 ms, behind the corresponding fixed selections of 9.90 and 9.95 ms. BM25 followed by 128 original scores met the empirical quality threshold at 9.64 ms. **A twofold gain requires less than 4.83 ms per question.** Query encoding by itself took about 8.7 ms. Search improvements alone cannot close this gap.

## What happens if we can inspect just one word match?

[Buying corrections separately](evidence/NEIGHBORS.md) recovered the exact lists at three, eight and 32 together on **1,896 of 1,953** questions. All 17,577 checks of the live rules against the offline trace agreed. At eight the new method made 21,463 detailed comparisons, 7.62 times fewer than a matched mixture of whole-passage searches. The fitted rule based only on cheap scores made 27,015 and got more joint lists right. Both preserved the same complete-evidence count at eight, including **zero of 509** four-source requests. In [31,248 actual calls](evidence/NEIGHBORS.md#do-those-saved-comparisons-make-the-reader-faster) the live correction took 11.00 ms per request. Reading all 58 candidates took 10.06 ms and returned four more lists in the correct order.

## Can we replace the model doing the reading?

[Replacing both book and question encoders](evidence/TWINS.md) reduced their stored weights, tables and tokenizer to 13.99 MB from 134.32 MB. The fully replaced reader returned complete support in eight on 596 requests. It gained 41 and lost 71 compared with its teacher. The original book vectors were absent from the reader but its own passage vectors were just as large. On the [unseen-relationship task](evidence/HALF.md), teaching a six-layer quote reader to predict whole sets gained 2.88 F1 points versus fitting directly on labels. The six-layer reader still scored 58.26 versus 66.06 for its twelve-layer teacher.

## Three goals and what the numbers mean

| Goal | Best supported result | Remaining obstacle |
|---|---|---|
| **Semantic zoom** | On 1,044 scientific papers a [nested quotation system](results/ladder_test.csv) scored 32.72 mean ROUGE-L at 48, 112 and 224 words. It gained 2.76 points over the earlier local system. On 19 novels, [ordered evidence](evidence/PATHS.md) improved early coverage by 0.63 points over the strongest selected direct mixture. | The stronger matched summary control scored 32.65. The 95% interval on that difference includes zero. Four-source evidence was complete in only 9.28% of questions at 32 passages for the ordered reader. Word overlap gives limited evidence about meaning. |
| **Drastically cheaper repeated inference** | In one [10,000-question run](evidence/SERVICE.md) the 128-token allocator took 46.08 seconds, 6.03× faster than verifying eight passages, including the collection write. Answer F1 changed by +0.30 points, with a paired interval of −0.33 to +0.95. Source hit rose by 1.49 points. | The same gain falls to 1.42× against the previous adaptive exit. In a separate comparison, giving a direct exit the same features reduced a 4.24× headline to 1.001×. The 2× target applies against the cheapest competitive alternative. |
| **Adaptive computation** | With three reads per question on average, the [priority model](results/reopening_test.csv) recovered 10,564 of 10,570 eight-read winners. It gained 3.42 agreement points over the best mix of fixed plans at that budget. | Answer F1 fell 0.26 points relative to the matched fixed mix. Agreement on [adversarial queries](results/reopening_adv.csv) fell to 90.07%. Strong agreement on familiar queries gives little protection against a change of topic. |

These observations come from distinct experiments. No single deployed method achieved all three together. The public benchmark names identify data sources. Searching an entire collection instead of receiving the correct passage, varying word caps and classifying sets of evidence all change the task. Published numbers using other rules cannot establish a leaderboard victory here.

## Can we show more evidence for the same total reading?

**Yes, if a reader can share words across questions.** On 109 contracts with 17 predefined statements each, we kept the same evidence scores and changed the word limits. A short answer can now use up to 192 words if another one uses fewer, with no increase in total words for that document. This removes a real constraint. At an individual 48-word limit, even perfect selection can cover only 422 of the 1,047 mentioned statements. The [flexible reader](evidence/ELASTIC.md) covered **742**, versus **374** with the fixed reader. Across three levels the change was **68.32% to 85.26%**, an adjusted gain of 16.94 points [15.31, 18.63]. Total words were 698,791 versus 698,792.

A different adaptive rule on the same inputs reached 85.13%. We cannot distinguish the two approaches on this sample. More concerning, the new first view was empty on 135 statements that actually had evidence. Keeping a first quotation wherever the old reader supplied one reduced that count to three, retaining 82.78% complete views overall. The [earlier specialist test](evidence/HINGE.md) had added only six complete views over the first pass under the old limits. More inference could not make the quotations shorter.

**Protecting a first answer.** We then gave credit for the first useful quotation as well as for the last missing one. The [protected reader](evidence/RETAIN.md) cut initial blanks to **two**, showed at least one correct passage on 917 of the 1,047 relevant statements, and kept 2,674 of the 3,141 views complete. That is four fewer on net than full flexibility. Its strongest matched alternative completed 2,675.

**Cost of the three views together.** The [live reader](evidence/ELASTIC.md#what-did-a-complete-service-cost) took 139.15 CPU seconds on all 123 contracts versus 729.14 for the public Laya model run with 17 statements together. With the same flexible display, complete views on the 109 rose from 81.15% to 85.26%, and evidence F1 from 73.32 to 75.57. The first pass alone already showed 84.75% at 39.19 seconds. A simpler local pricing rule tied the 800-window mixed reader at 135.82 seconds. Extra verification matters much more for identifying relevant evidence than for displaying it.

## Did that work on new questions?

**Sharing the word allowance did.** We froze the planner and trained a source predictor for each new setting. On [two new collections](evidence/TRANSFER-ZOOM.md) it gave more complete answers for slightly fewer words across each document. The confidence intervals account for all eight primary comparisons.

| Question set | All required evidence, fixed | Flexible with protection | Change in points | First hit, fixed to flexible |
|---|---:|---:|---:|---:|
| [102 CUAD contracts](results/checklist_cuad_test_effects.csv) | 60.69% | 73.39% | +12.70 [10.54, 14.79] | 54.66% to 70.66% |
| [953 MultiRC questions](results/checklist_multirc_test_effects.csv) | 45.58% | 52.47% | +6.89 [5.33, 8.46] | 79.64% to 75.24% |

The first-hit problem is still open. On the contracts, 253 short answers touched a required passage without showing a whole clause. On the questions, 84 lost their first useful sentence and only 42 gained one. Another adaptive objective on the same scores beat ours by 1.05 points on the contracts and effectively tied on MultiRC. These are excerpt coverage results. The CUAD experiment uses [public saved predictions](https://arxiv.org/abs/2609.13274v1) with uncertain training overlap. The MultiRC reader sees the questions alone, with all answer choices removed.

## Can we repair the missing first sentence?

**Model which sentences belong together.** On the same MultiRC questions, [a new equation](evidence/PARTNERS.md) predicts the possible sets of supporting sentences. The reader now found a useful first quotation on **776 of 953**, up from 717. Complete displays rose from 1,500 to **1,536 of 2,859**, at eight fewer words overall. At the smallest setting alone it completed 19 fewer answers. A benefit on average can hide a cost at one level.

We made a control that preserved every predicted probability for each individual sentence and the distribution of how many sentences were needed. Erasing only the remaining links between sentences lost 28 complete views. That difference was **+0.98 points [0.29, 1.75]** after adjustment. Using the links with a common distribution of counts scored almost as well. This is a follow-up on known test outcomes, and the observation is about choosing evidence, with no speed claim.

## The decision that changes the reader

**Make linked excerpts the normal zoom view.** Let each expand locally. A single rectangle of text has a hard limit when the answers sit in different chapters. We have [proved how to find the strongest possible single window](THEORY.md#276-how-many-answers-can-ever-fit-on-one-screen), even for a reader that knows the correct locations. We also [tested separated excerpts](results/window_evidence.csv) that have to find those locations for themselves. They used the same learned scores as the ordinary window.

| Word limit | One learned window | Best single window with the key | Linked excerpts | Best separate excerpts with the key |
|---:|---:|---:|---:|---:|
| 128 | 13.99% | 16.61% | 14.80% | 20.35% |
| 512 | 21.59% | 26.59% | 33.25% | 79.03% |
| 1,024 | 23.12% | 28.44% | 39.75% | 96.53% |
| 4,096 | 27.83% | 33.25% | **54.27%** | 100% |

Each entry is the fraction showing **every** marked paragraph in full, averaged equally over 19 novels with 1,861 eligible questions. Both learned displays keep everything already shown. At 4,096 words the gain of linked excerpts over the best possible single window is **21.02 points**. All 19 titles benefited. The [paired 95% interval](results/window_effect.csv) runs from 18.09 to 24.07. This follow-up reuses the books and their earlier predictions. It shows a limit of the display rule. It does not show that the learned method beats other systems that also use several passages.

At the same 4,096-word limit, **only 12.06%** of four-source questions had complete evidence in the linked view. There was room for every one. Finding the other sources is the next obstacle. A [faster planner](results/window_timing.csv) cut the one-window calculation from 7.40 to 0.26 seconds on 1,953 requests and preserved every address. It could not make the paragraphs closer together.

**Trying to find the last source.** A new [reader](evidence/MOTIFS.md) follows a shared word, then a different clue within that theme. At 32 paragraphs it recovered all four sources on **49 of 480** questions. The previous conditional model found 55. The main test failed. At a separate 4,096-word limit it found 80 complete sets versus 67 for the starting search. Averaging over titles gave 17.09% versus 14.45%, an exploratory difference of 2.64 points [0.58, 5.12]. The new overall rate was 55.73%. The best development choice followed just one connection. Increasing the number of numerical steps did little.

[What is actually stored](README.md#1--what-is-actually-encoded) · [Evidence across zoom levels](#does-a-longer-view-lead-to-a-better-answer) · [Answer cost](#what-did-the-larger-timing-run-show) · [Remaining work](#remaining-bottlenecks-in-priority-order)

## Does a longer view lead to a better answer?

A Qwen3 4B reader answered the same 228 questions on 19 novels at four increasing word budgets. The test began with [76 questions](results/turn_test1.csv) and added two panels. The [corrected grades](results/triangle_effects.csv) use the paired replay. [Original time](results/turn_pool3.csv) includes earlier replies and reuses the input context. The correction does not give a new service time.

| Words allowed | All marked passages in view | Corrected F1 | Original time per question |
|---:|---:|---:|---:|
| 256 | 65 / 228 | 23.27 | 2.75 s |
| 512 | 78 / 228 | 23.16 | 5.37 s |
| 1,024 | 101 / 228 | 22.92 | 9.47 s |
| 1,536 | 103 / 228 | 22.83 | 13.85 s |

Complete evidence increased by [16.67 points](results/turn_pool3_diff.csv) with a 95% interval of +12.72 to +20.61. F1 changed by −0.44 points [−2.64, +1.58] in the regraded title comparison. On 38 questions gaining the last missing source, F1 improved on 13 and fell on 12. Giving just the marked sources produced 31.28 F1. The reader abstained less, from 21 to 4 times. It wrote 39 words on average at the top level, against about 8 in the references. Similarity rose overall but stayed nearly flat on the 206 questions answered at both ends.

**A fresh set of 228 questions changed the diagnosis.** We asked the same model for a short phrase that kept all necessary qualifications. At 1,536 words of evidence this change alone raised F1 from 20.79 to **30.52**. Generating all four answers originally took 13.31 and 10.43 seconds per question respectively. More than nine seconds still went to reaching the first token of each response.

| What the concise reader saw | Corrected F1 | Gain from the full selection, adjusted interval |
|---|---:|---:|
| Initial 256 words | 27.00 | +3.518 [+0.029, +7.145] |
| Same initial text, then replacement passages from the book | 26.16 | +4.357 [+0.458, +7.758] |
| Chosen passages up to 1,536 words | 30.52 | Reference |

The gain over the starting answer now passes the original adjusted word-overlap test. Its lower limit is close to zero. A [calculation over every title resample](results/percentile_checks.csv) brackets the lower endpoint at +0.0745 to +0.0756 points. In this second set, 38 questions also gained complete support. Their F1 rose by 12.71 points. The 64 with all required passages already present lost 2.13. These groups are known only after grading. Can we tell them apart in advance? [Corrected study](evidence/TURN-REVISED.md) · [Paired comparisons](results/triangle_contrasts.csv) · [Original report](evidence/TURN.md).

## Could a finer field solve the excerpt problem?

On the [already graded concise questions](FINISH-PAID.md), a model ranked the chance of gaining the last missing paragraph. The top quarter contained 21 of the 38 gains. Uncertainty about the initial reading found eight. Predicting which answer will improve is harder. Giving the controller the true paragraph labels and paying to complete as many as possible improved the evidence count from 79 to 101 but reduced F1 slightly in this replay.

We then allowed **a contiguous run of sentences** from each paragraph within a 256-word view. On the [eight development books](FINISH-FIT.md), the average rate of touching every required source rose from 24.90% to 37.05%. Including every required paragraph in full fell to 24.06%. Both outcomes can occur together. The reader can now see an answer it would have missed, but it can also lose a qualification.

**Numerical precision is a small part of this error.** On [683 development questions, at two word limits](FINISH-VERIFY.md), an integer checker certified the best possible utility for all 1,366 menus. At 256 words, an exact solution changed 79 displays and improved the score by 0.000615 on average on a scale from zero to four. That proves an optimum for the stated quality estimate. It says nothing about whether that estimate captures truth.

The [1,366-question answer experiment](evidence/FINISH.md) finished. The 19 novels were familiar, the questions disjoint from the previous 456. We ran **9,830 independent calls** across six primary settings and four supplementary checks. At 256 words the field scored 31.58 answer F1 against 25.14 for the released LEAN-base compressor, 31.60 for the same scores with the nonlinear terms removed and 31.55 for the certified optimal selection. Better optimization under this particular model has essentially no effect on answers.

The long view gave 30.66 F1 with intact support on 43.41% of questions. The shorter field recovered 26.65% intact. Its measured component total was 3.75× cheaper with the index ready, compared with that long view. It cost slightly more than the ordinary short view. None of the cheaper alternatives kept both outcomes within one point of long. Predicting **when the last source will appear** increased intact evidence from 33.62% to **35.58%** at the same input-token allowance [gain +0.63 to +3.42 points]. The F1 advantage over a mixture of fixed reading depths remained uncertain.

## Can another AI generate the field in one pass?

**Yes for a fixed family of ranking equations.** We built a [6,992-parameter network](evidence/BRUSH.md) that predicts an entire curve for each candidate. Initially it ran 255× faster than direct 16-node integration. A [faster exact solver](results/flip_test.csv) cut the advantage to 10.8×. With a [new exact Fourier sweep](evidence/HARMONIC.md), the advantage is now **3.53× for computing all 32 prices**. The latest matched run took 0.213 seconds for the network, 0.753 for exact integration and 0.151 for a two-point approximation that was more accurate than the network. The much larger cost of actually reading posts is separate.

The approximation changed 83 top results. Increasing the number of integration steps from one to 64 took the retrieval score from 32.76 to 35.61. The analytic solution of the learned field reached 35.64. The exact reference scored 35.58 and a simple prior scored 35.65. With [identical networks trained in 12 matched pairs](results/brush_matched_diff.csv), learning the curve improved integral accuracy by 7.15% on new ordinary examples and lifted retrieval by only 0.067 points. Difficult inputs still produced large errors. Returning words requires a recoverable source.

**A positive result for adaptive resolution.** We proved when a coarser calculation is sufficient to choose exactly the same posts. The [new method](evidence/HARMONIC.md) used five field samples per question and rechecked 273 questions at eight additional depths. It took **0.337 seconds** versus 0.784 with exact integration and 1.772 for the [previous adaptive solver](evidence/PRECISION.md). An [independent integer check](results/harmonic_proof.csv) certified every purchase across all 223 queues in another 7.706 seconds. A fixed five-point approximation also selected the right purchases here in 0.310 seconds. Neither the speed nor the proof covers the truth of the answers.

**Can we enforce a conservation law for the neural output?** We [repaired the predicted curves](evidence/CONSERVE.md) so each contribution stays within its theoretical limits and the total matches the increase in expected reward. On 1,024 new extreme input vectors, the root mean squared error of the individual contributions fell by **94.4%**. On the forums it fell by only 1.84%. The largest individual error in a question increased on 3,554 of 10,901 questions. Ranking quality changed by −0.016 points. Across 288 real examples, 32 measurements of the total drove its trajectory error down from 647 to 0.91 millionths with a signed correction. The final individual prices were mathematically identical to those from a single total measurement. This is a concrete limit of increasing one type of resolution.

## Can an equation support a million positions?

Yes for a structured probability law. In our [scale experiment](results/anchor_scale.csv), a new [algorithm](THEORY.md#223-price-a-joint-explanation-using-its-missing-positions) compiled 1,048,576 positions into a list of changes in 0.31 to 0.68 seconds per synthetic case. In the rare-event example it stored 55,672 views in 5.75 MB as changes to a selection. The original source, model and an estimate of the probability of needing each span are additional inputs. A dense table with a byte per position and word limit would take 34.6 TB. That is a calculated size, not an array we allocated or a measured compression ratio against a competitive algorithm.

**Why more resolution can fail.** In a separate dense synthetic field, we recovered every one of 1,048,576 positive increments across 17 topics by computing their logarithms. We then [bounded every possible display](THEORY.md#241-an-integer-certificate-for-the-dense-field). Even the best half has less than a one in 2³⁰⁰⁶⁹ chance of complete evidence. This reflects the deliberately dense requirements.

We gave some credit for complete evidence and the rest for partial coverage. As a price per position changes, each optimal intermediate view must beat both reading nothing and reading everything. The [number of intermediate views](results/sheet_weights.csv) falls from **175,526** at 10% weight on completeness to **12** at 30%. Above roughly **33.01%** the display jumps straight to full. These counts are certified for this particular example. They explain why we should offer an overview and a separate indication of which claims are fully supported.

## Can changing the price by one machine step select the wrong text?

Yes. The [exact audit](evidence/DYADIC.md) confirmed all 989,994 supported views of a million-position independent example. The slower reference had lost significant distinctions on smaller inputs. Even with the correct list, the log-price lookup selected a different set on **1,476,507 of 2,969,979** deliberately difficult requests at or within one machine step of a change.

We [proved](THEORY.md#288-an-exactly-rounded-slider-at-any-machine-price) how to store a single rounded price per change to return the exact view for every nonnegative finite binary64 price under this law. The new lookup made **zero** errors. For a million widely distributed prices both versions already agreed. The corrected lookup took 0.150 seconds, against 0.156 for the previous one. It needed 5.56 seconds to build the certified schedule, 0.69 to convert it and 0.65 to verify it. This fixes repeatability near a switch. It says nothing about whether the model chose the right facts.

## How much does planning all views at once buy?

The [shared quotation experiment](SHEET-NEST-CHOICE.md) gives 17 statements about one document a **single** expanding display of 112, 256 and 512 words. In the 123-document test, the original planner bounded the best possible predicted reward to within 0.000003 on 368 out of 369 reader–document pairs. In a [follow-up](NEST-PRICE.md) we put a price on one word limit at a time. This let us rule out expansions that could never repay the words they used. The [smaller table](results/nest_price_cost.csv) met tolerance on **all 369 pairs** at one quarter of the original forward capacity. The one repaired case took 0.048 seconds. On the other 368, search time went from 48.27 to 46.47 seconds. The paired speed ratio of 1.04 had a 95% interval of 0.95 to 1.18.

Only one schedule changed. **No measured human score changed.** On the 1,188 statements with supporting or contradicting evidence, the public reader had the right conclusion and showed all marked sources **46.13%** of the time on average. A [simpler broad-first plan](results/nest_diff_external_test.csv) got 46.07%. The [shared reader](results/nest_diff_shared_test.csv) scored 45.65% versus 45.51%. The unresolved problem here is predicting which evidence a human needs.

## Which answer loses when many share the same reading?

A [follow-up](evidence/SOLE.md) found an important exception to the average result. One common display helped statements that used a quotation another statement also needed by **5.55 points**. It hurt statements depending only on their own evidence by **5.36 points**. The comparison splits the word budget first, then merges overlapping results and fills the room it saved.

We changed the equation to give extra credit for complete evidence when the planner predicts no other statement will use it. It recovered 3.62 points on the unique cases and retained 3.71 points of the advantage on shared cases. Overall the three plans scored 44.36% for the split rule, 45.51% for planning together and **45.88% for the new compromise**. The new rule still trailed the better specialist within each group. This follow-up reused the documents that exposed the problem.

An independent version scored 45.79%. A [specialized calculation](results/sole_wall.csv) reduced its planning time from 14.26 to **3.44 seconds** with every quotation unchanged. Both implementations used the same independently estimated marker law. The speed ratio measures the planning stage after the model has read the source.

## Can the reader tell when to buy help?

In a second test each statement gets its **own** expandable 48, 112 and 224-word answer. A 34-million-parameter model shares each pass across 17 known statements. We combined its evidence estimates with a word-based classifier. A policy can pay a specialist to reconsider a particular statement. An inspection succeeds when the verdict is right and the reader sees every required quotation. Correctly saying a document is silent also counts.

Across all 2,091 decisions the [buyer](results/opinion_scores_test.csv) used 1,605 of 13,004 possible specialist windows and revisited 390 decisions. It helped 59 and harmed 34. Mean inspection rose from **70.97% to 71.83%**. Reviewing every statement got **72.04%**. The buyer beat the selected direct rule by 0.69 points, but the [adjusted interval against random review](results/opinion_diff_test.csv) ran from −0.19 to +1.70. On statements that actually need quotations the buyer trailed full review by 1.54 points. The all-statement average hides that loss.

Against a [recent packed reader](CLEAN.md) on the 109 documents with less overlap with training, our one-pass method scored **72.81** evidence F1 versus **74.59**. It showed full evidence within the three budgets on **67.97%** versus **66.79%** of the mentioned statements. Neither advantage is decisive. Paying for the public specialist throughout and combining both systems yielded [77.11 F1](results/clean_scores_external.csv). That is a more expensive system. We cannot claim the same result at the one-pass price.

**Actual cost.** In [fresh execution](results/opinion_live_test.csv) over all 123 documents, shared scoring took 82.86 seconds, the selective buyer 473.31 and full review 3,123.98. This is a 6.60× improvement against full specialist access. The buyer took 5.71× the time of the first pass by itself. A direct buyer took 517.20 seconds for almost exactly the same number of specialist windows. This was one complete run per policy. The [audit](results/opinion_parity_test.csv) found no differences from replay in purchases, decisions or delivered excerpts.

## Can we pay for just the missing pieces?

A [finer purchase rule](MARKERS.md) selects individual windows and changes a local score only after every window covering its marker has actually been bought. In a [masked replay](results/marker_scores.csv) on the same 109 documents, evidence F1 rose from **72.81** to **74.70**, **75.85** and **76.62** with limits of 1/32, 1/16 and 1/8 of the specialist windows per group. The largest of those limits used 1,611 of 13,004 windows across **all** 123 documents. Full review with the same local update scored 76.45 at its own threshold. At one eighth, complete source coverage at the three word limits was 68.32%, up only 0.35 points over the first pass.

The [adjusted differences](results/marker_diff.csv) on F1 were positive against the first pass and random purchases. Against the packed public reader the gain was 2.04 points with an adjusted interval from −0.34 to +4.31. A simpler fixed price scored **76.57** at the same allowance. So far the strongest evidence is for choosing the unit to review. A continuously adjusted price has little demonstrated advantage. A window count alone cannot establish wall time.

**Timed specialist review.** On [a fresh CPU run](evidence/MARKERS.md) the one-eighth rule took **229.32 seconds**, against 1,615.56 for full local review, 2,365.74 for public Laya at four statements per pass and 715.60 for Laya at seventeen. This gives **7.04×**, **10.32×** and **3.12×** respectively. The corresponding evidence F1 scores were 76.62, 76.45, 74.63 and 73.32 on the 109 documents. There were no changed purchases or returned excerpts against the matching replay. The simpler rule took 226.49 seconds and got 76.57. The one-sixteenth option took 133.85 seconds with 75.85 F1, within one point of full. This applies to the inventory of 17 statements and uses hardware shared with other work. Each comparison here uses services interleaved in this run.

## Can all the best excerpts fit on one slider?

On the [first 1,044 papers](results/route_sizes_older.csv) the answer was **no on 975** of the long displays. Even with the exact reference, keeping a contiguous view of the offered text and adding one eight-word block at a time cost 0.18 points of [average match contribution](results/route_summary_older.csv). The best nested path scored 17.83 and reselecting independently at every width scored 18.02. Both figures give credit against the final offer's fixed length. They use a different metric from the three-summary evaluation above.

The learned paths scored 16.24 versus 15.77 for the same architecture trained on whole scores and 16.28 for the equally informed direct interval model. A benefit of supervising the **inside** of a summary is more plausible than an advantage of a particular differential equation. A second [planner](SUBVIEW-CLOSURE.md) lets a screen wait until it can show protected words together. It [removed every recorded violation](results/closure_summary_older.csv), down from 43.97% of long offers with at least one offending screen, at a cost of 0.07 points. It checks a short list of markers. Implication checks cannot establish meaning. Requiring intact quoted runs on the same grid left 37.14% of intermediate screens empty, a reason to [use the actual word boundaries](SUBVIEW-QUOTES.md).

**The boundary fix.** On the same [earlier long offers](results/quotation_summary_older.csv) we let whole quotations enter as soon as the words actually fit. Empty screens fell from **37.14% to 3.31%**, and then to **1.50%** when complete quotations could enter from different parts of the text. Match contribution increased from 6.78 to 15.02 to 15.82. The earlier word scorer reached 15.63 under the same final rule. We checked [17,054,720 possible combinations](results/quotation_cost_older.csv) on the long offers, with at most 16 quotations each. That exact search grows exponentially. The short offers contained only one quotation each. Requiring that one to remain whole makes every intermediate screen empty.

**A mathematical limit.** Take the source `abc` with references `cab` and `acb`. Every contiguous chunk receives identical ordered-match scores against both. Show just `ac` and the scores become one and two. Our [new equation](THEORY.md#271-a-completion-of-the-interval-field-for-separated-quotations) estimates the missing responses. Even given every true contiguous score, its choices scored 17.31 versus 18.46 for the best possible schedule with the answers. There is real information in *which* nonadjacent passages go together.

**A test on 919 additional papers.** The new [reader](results/subview_summary_remaining.csv) scored 29.80 average ROUGE-L at the three requested summaries, compared with 29.81 for the matched control. The adjusted difference was −0.01 points [−0.11, +0.09]. Absolute scores on different populations do not measure progress. On the [long offers](results/quotation_summary_remaining.csv), keeping whole quotations and letting them enter at real word boundaries again cut empty intermediate screens from **34.65% to 3.16%**. Allowing separated quotations reduced this to **1.32%**. It added 0.80 contribution points [0.66, 0.94]. In the [stronger comparison](results/sets_diff_remaining.csv) the path learner surpassed direct subset prediction at long displays by 0.13 points [0.04, 0.23] but tied at medium and tied the transferred approach. Three of the six primary tests passed. A better way of expanding a quotation is valuable even while selecting a better summary remains unresolved.

## How fast can a specialist be when the questions are known?

We measured [all 123 documents and all 17 fixed statements](results/clean_live_time.csv) through delivery of original quotations, with two CPU threads. The [quality scores](results/clean_live_scores.csv) use the 109 documents with less training overlap. Each method supplied the same output format.

| Reader | Warm seconds | Evidence F1 | Average precision across topics | All sources shown |
|---|---:|---:|---:|---:|
| Public Laya, four statements per pass | 3,777.47 | 74.63 | 84.74 | 66.73% |
| Public Laya, seventeen per pass | 1,129.31 | 73.32 | 83.41 | 66.25% |
| Vectorai, shared encoder and evidence model | 79.66 | 72.81 | 83.37 | 67.97% |
| Same local inputs, direct alternative | 80.71 | 72.84 | 83.63 | 67.94% |
| Vectorai with six layers | 41.25 | 72.54 | 82.27 | 67.43% |

The shared reader was [14.18× faster](results/clean_live_ratios.csv) than the seventeen-at-once public version and 47.42× faster than the four-at-once version. Against the latter it lost 1.82 points of F1, outside the intended one-point tolerance. Against seventeen at once it lost 0.51 points, with a [95% interval](results/clean_live_diff.csv) from −1.95 to +0.92. Its speed ratio against the direct local alternative was 1.01 [0.96, 1.07]. The main advantage comes from knowing the questions in advance and sharing work. The public model also supports unfamiliar statements. This timed test used the official list order, which [changed some public predictions](results/clean_live_parity.csv) relative to the saved scores above. Setup, concurrent machine load and claim packing matter.

**A stability problem hidden by F1.** Keep the same public checkpoint, CPU and passages. Change statement order using the other published schedule. At seventeen statements per pass, [3,660 of the 6,273 excerpt views changed](results/permutation_changes.csv), although just 164 of 171,037 evidence scores crossed the selection threshold. Evidence F1 on the 109 documents moved −0.24 points [−0.75, +0.27]. At four statements per pass, the order also changes which statements share a call. It changed 4,560 excerpt views and F1 moved +0.34 points [−0.38, +1.09]. This is a [two-order sensitivity test](PERMUTATION.md). Count changed source sets, lock the input order when citations must be stable, and check the returned text as well as mean answer quality.

## What did the larger timing run show?

We ran [111 configurations](results/focus_live_test.csv) on the same 10,000 questions. The 112-token policy took **40.02 seconds versus 282.86**, including setup. Its answer F1 was 83.17 versus 83.41, with a paired difference of −0.25 points [−0.77, +0.36]. Source hit rose by 1.15 points. This 7.07× ratio against eight full reads fell to 1.09× against the prior 112-token policy and 1.05× against a simple alternative. A 160-token policy was 5.28× faster than eight reads and improved both overall metrics. On the 140 difficult questions, F1 was only 16.90 and 24.00, respectively, versus 42.69. These leaders were selected after timing. [Individual intervals](results/focus_live_test_diff.csv) omit the cost of selecting the best row.

## Can we preserve the hardest answers while spending less?

**A new live comparison found a better tradeoff.** The system first checked one likely passage, then estimated which other passage could change the winner. It could assign more checks to a difficult question at the expense of an easier one. In the [same timed run](results/reopening_live_test.csv) on 10,000 distinct requests, the three-read policy retained **9,984 exact source-and-span choices**. The simpler rule that capped each request at three used essentially the same time and retained 9,621. Both scored well on average. Only one kept the hard-case score.

| Rule | Total seconds | Exact choices changed vs eight | Answer F1 | Hard F1 on 140 |
|---|---:|---:|---:|---:|
| Eight full checks | 283.55 | 0 | 83.41 | 42.69 |
| Fixed three, informed by the first check | 132.08 | 379 | 83.49 | 21.23 |
| Adaptive, two on average | 103.80 | 101 | 83.61 | 41.33 |
| **Adaptive, three on average** | **132.27** | **16** | **83.46** | **42.69** |
| Adaptive, four on average | 165.10 | 3 | 83.42 | 42.69 |
| Earlier 128-token rule | 47.56 | 1,529 | 83.71 | 20.51 |

The three-read policy's [2.14× ratio](results/reopening_live_test_diff.csv) [2.13, 2.16] is against eight full reads. The speed advantage disappears against fixed three. Its benefit there is where it spent those reads. The policy changed [14 source passages and two additional spans](results/reopening_live_test_matches.csv) relative to eight. Earlier replay on 10,570 requests had no differences at four. The fresh service used different blocks, a distinct subset of requests and fresh numerical execution. Its three discrepancies at four defeat a claim of exact live agreement. We also cannot generalize one small difficult subset to all unfamiliar questions.

## Could we get closer to one check per answer?

The [short-first policy](evidence/RECOVERY.md) can return to the same passage at full length and also consult other candidates. On 10,570 ordinary questions, replay used **1.72 checks** per request with F1 of **83.39 versus 83.44** for eight full checks. F1 on the 153 hard questions was 42.82 versus 42.26. The uncertainty interval for the difference goes from −3.03 points to +3.90. Spending the same token allowance but forbidding another look at that passage reduced mean F1 by 0.34 points [0.17, 0.54]. A simple rule buying the most likely gains per token got within 0.03 points.

The cheaper policy made a different passage or span choice on 964 questions. On **852** of those it never saw the eventual full-reader winner. Even perfect final selection among the replies it received could repair at most the other **112**. On 3,000 adversarial questions there were 1,240 differences, **1,207** of them due to missing replies. F1 on the hard group dropped from 16.12 to 12.18. We can retain a strong mean score while losing the answers that need the most investigation. These are counts of reads in a simulation. The [live test](RECOVERY-LIVE.md) measures actual time for new arrivals and adds three new collections held out from the policy selection.

**The additional live workload is now complete.** On [30,000 questions from separate training articles](evidence/RECOVERY.md#live-requests-on-three-additional-collections), charging for the indexes and every response, the 256-token rule took 216.39 seconds versus 822.55 for eight checks and 295.82 for the prior two-read rule. It lost 1.12 F1 points overall and 2.00 on the 480 difficult questions versus eight. Allowing a second look at the same passage added 0.41 points [0.31, 0.52] at the same budget. The strongest 320-token greedy rule cost 270.75 seconds and met all four one-point limits on the observed means.

**What can be seen outside a short window?** [Four newly trained readers](evidence/OUTSIDE.md) compared a differential equation carrying information in from each cut edge with simple averages, local features and no additional features. On 3,072 design questions with four reads of 48 source tokens, the transport reader reached 80.60 F1 versus 79.04 for the original model and 80.44 for averaging. The gain over averaging was uncertain. Even choosing among its four extracts with the answer key could score only 83.38, below the 83.94 floor.

[Reopening passages when necessary](evidence/RECHECK.md) helped. Showing the short answer to the purchase predictor added 1.06 F1 points [0.21, 2.04] at a 256-unit cap. In that case the first and later replies together lacked the full model's exact answer on 152 of 156 differences. None of the 2,556 settings kept mean F1, source accuracy and both difficult-group means within one point. This was the selection sample. The [live comparison](COURIER.md) uses fourteen locked services.

## Could a better router alone halve the time?

**No for these measured blocks.** We let a hypothetical chooser see every score and time in advance. It could pick any of 33 readers separately for each batch of up to 128, at no routing cost, and pay just the cheapest index in each collection. On the three additional collections, the [lowest possible expected bill](evidence/FRONTIER.md) that stayed within one point on all four outcomes was **151.96 seconds**. Half the previous two-read bill was **147.91 seconds**. Half the cheapest qualifying single system was **135.38 seconds**. Eliminating every recorded allocation stage still cost 151.11. The [exact certificate](output/reader-frontier.json.gz) covers those recordings, not a new reader, different grouping or an individual choice within a batch. Removing the difficult-case constraint lowered the best bill to 141.16 seconds.

## Could we decide separately for each question?

With the answer key and all 33 recorded replies, a chooser could reproduce every original location and quotation on 30,000 requests for **82.74 verifier tokens each** on average. Preserving each individual grade cost **51.41**. Protecting only the four averages within one point required just **30.09**. If the choice was shared between questions with the same first three cheap ranks, the best cost under that last criterion rose to **160.74**. These [verified optima](evidence/INVOICE.md) expose the value of knowing which question needs help. They exclude the costs of finding out and do not predict the timing of a new batch.

## What actually went wrong when we bought shorter views?

We gave each competing passage its [own width](evidence/RADIUS.md). At 160 tokens per question, the variable-width policy acquired the full reader's exact choice on **9,714 of 10,570** questions compared with **9,587** for a fixed challenger width. It returned 9,349 versus 9,403. Even if the correct answer is on the screen, the reader still has to distinguish it from its competitors.

A [new calculation](evidence/RIVALS.md) predicted how the competitors' scores could change if they were all read in full. Without another purchase it returned **9,510** correct choices. A simple rule keeping the highest latest score got **9,509**. The model improved agreement but reduced answer F1 against human references by about 0.4 points. After strengthening both sides on development, the variable policy lost 34 matches on ordinary questions and 64 on adversarial ones. The strongest reason to choose the next read is that it could change a decision for the better.

## Can we predict when the next read will hurt?

An extra passage can replace the right answer with the wrong one. We measured the [signed change](evidence/DISPLACEMENT.md) as each of eight possible purchases joins competing replies. Four quadrature points were sufficient for an exact training label. The practical bottleneck was predicting this change before seeing the new reply. With a 224-token allowance the selected policy spent **1.55 checks per question** and reached **83.53 F1** versus 83.44 for eight checks. It beat the best fixed mixture at the same actual token bill by **0.73 points** [0.17, 1.10]. On the 153 hard cases it lost 1.15 points against eight and on 174 adversarial hard cases it lost 5.09. The policy missed the one-point floor. These are replayed purchases, without a new service timing.

## Can we tell which sentence matters?

The [2Wiki test](evidence/TWOWIKI.md) asks for every supporting sentence among ten supplied candidate articles. On 12,576 public development questions, the title selector reached **99.36%** exact. The sentence reader reached **88.98%** exact and 94.41 F1. The targets were 95% and 98%. On the matching December release, the [published Beam article predictions](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/2wiki_pred_best.json) got 99.94% of title sets right. Passing these through our sentence reader raised December exact support only from 91.09% to 91.58%.

With the quick title selector, the adaptive reader purchased 23,770 of 152,883 second-reader lines. Its **88.64%** exact evidence beat the best fixed mixture at equal review volume by 1.37 points [0.80, 1.75] and trailed full review by 0.17 points [−0.38, 0.00]. A direct risk rule reached 88.70%. On [10,000 new requests](results/twowiki_live_apr.csv) the adaptive reader took 6.80 seconds against 18.79 for full review. The adaptive system did not beat a cheaper margin rule by enough to justify the speed target. These are times to return evidence addresses, without an answer model.

**Exact retrieval of a known location is a different problem.** Both releases preserved the order of every non-whitespace character. By storing the two endpoint positions of a known citation, we [moved all 30,687 quotations](evidence/COORDINATES.md) exactly between editions. Sentence numbers alone failed on 289. Direct substring search also worked in every case. The first 13 binary levels of position were sufficient and further refinement did nothing. Even on the 6,489 stable questions needing a later sentence, the April reader still missed 1,116. This motivates [predicting the position of a fact before a question arrives](PREDICATES.md).

## Can one equation answer several questions about a source?

We have a [working example](FLOWS.md) with 34 possible relationships. A shared neural network reads the source in both directions. At each token it supplies a target and an attraction rate for each component of the hidden state. Solving $z'=r(v-z)$ passes information to the next position. A final layer supplies two lists of scores per relationship, suggesting where a phrase starts and ends. Questions select channels. The same article can supply the date of birth and date of death of a person. A comparison of lifespans needs **both** dates for each person. The predictions can be wrong, even though each displayed phrase has a real source.

On 8,335 [April control questions](results/fact_apr_control_curve_flow64_4.csv) kept out of fitting, the most likely phrase had all 34 channels available. The [resolution experiment](results/fact_apr_control_curve_flow64_4_states.csv) without a stored quotation illustrates how the levels differ.

| Steps per token | Score error, RMS | Questions with different quotes from exact | Different answers | Correct answers |
|---:|---:|---:|---:|---:|
| 1 | 0.40069 | 357 | 101 | 7,990 |
| 4 | 0.11703 | 100 | 28 | 7,999 |
| 16 | 0.03040 | 29 | 7 | 8,000 |
| 256 | 0.00192 | 4 | 1 | 7,999 |
| 4,096 | 0.00012 | 0 | 0 | 7,998 |
| Direct exact update | 0 | 0 | 0 | 7,998 |

The [closed form](THEORY.md#322-a-neural-gradient-field-along-each-direction-of-a-document) computes the result of all implicit steps without a loop. The model emits all channels and the numerical comparison retains the requested ones. Finer grids matched the exact update more closely. They could still turn a correct answer into an incorrect one. The direct exact gate has a known equivalent in recurrent networks.

On the same [training control questions](results/fact_apr_control_sets.csv), allowing several values per property gave 98.62% answers and 95.56% relationship sets correct. Requiring the answers, relationships and the sentences containing all quoted values to match at once gave **90.56%**. The first-phrase rule with duration handling gave 87.82%. Predicting sentences independently raised the multi-value score to 92.25%, while 3.19% of questions had some quotation missing from the stated support. These are training diagnostics with many previously observed facts. The public development questions have a different composition.

The [bounded probability calculation](results/fact_apr_control_integral.csv) checked 2.89 candidate values per question versus 3,083 for the full marginal decision and reproduced every decision. The normalization, indexing and source encoding were already paid. Taking a single peak was slightly more accurate. This is a distinction between approximating a chosen mathematical target and selecting a good target.

## Which of those results held up beyond training control?

**The 64-unit flow located the right property at the right coordinates more often than its equally wide local control**, 68.98% versus 67.26%. The advantage was 1.72 points [0.51, 2.75]. A six-layer attention reader still did better at 73.76%. The [April public evaluation](evidence/PREDICATES.md) included 12,576 questions. With one numerical step per token, 8.56% of the questions changed quotation against the exact solution. At 1,024 and 4,096 steps none changed. Most of the answer errors survived.

With aligned training observations and multiple allowed values, the reader matched **88.73% of answers, 91.54% of sentence sets, 85.49% of claim sets and 83.65% of all three together** using the authors' rules. The last measure improved by 0.80 points [0.23, 1.68] against a matched local model. It fell to 76.19% where the referenced sources were absent from the writer fit. In another experiment the small flow could decide which articles to pass to the six-layer reader. It used 10.59% of available **additional** tokens and reached 81.06% joint exact versus 79.55% for the strongest static mixture and 81.63% for buying every upgrade. This latter comparison fixes one quote per field. Neither run establishes a speed ratio against another complete service.

## Is it worth preparing every answer?

**Only if enough of the answers are used.** On [10,000 distinct questions](evidence/FACT-COST.md) building 1,561,960 positions ahead of time took 16.41 seconds. Answering cost 3.87 more, for a total of 20.28 seconds. Retaining just the properties requested cost **8.75 seconds** from an empty index for the same grades. Only 574 of 11,543 calls that needed a model repeated a source and property. With those 10,000 answers already selected, opening all the cited articles took 51.52 ms, plus 584 ms if we had to reorganize the raw inputs again.

A reader that could call for help reached **81.20%** joint exact in 49.69 seconds versus 81.75% in 127.01 seconds with a deep model alone. A simpler estimate of risk cost only 44.85 seconds at 80.83%. More important, allowing several quoted values and using a cheap test to select candidate articles reached 83.48% in 10.97 seconds. The latter changes the output rule. Choosing the right scope of the answer helped more than choosing a deeper network.

## Can one paid answer be reused for a different question?

A reader that found where a film's director was born has usually already identified the director. We can ask that earlier question, using the same evidence. Simply repeating the old text worked on only 5.57% of [12,576 changed questions](evidence/ALTER.md). Even the old reader rerun from scratch got just 36.49%. We taught it to recognize an explicit request for one intermediate fact and to separate the requested comparison from its operands.

After diagnosing the failure on a tenth of the questions and four examples, the [remaining 11,277 cases](evidence/INTENT.md) rose from 54.06% for the first repair to **90.40% fresh and 92.58% with compatible previous quotations**. The simpler reader with the same privileges reached 92.34%. On forms missing from the diagnostic examples, reuse scored 82.81%. The main improvement came from interpreting the question and retaining useful intermediate values. The previous benchmark had already been studied. These are exploratory results.

When the articles changed instead, the old reader still lost about seven answer points. We [verified every earlier quotation](evidence/ALTER.md#how-much-of-the-support-loss-is-an-address-issue) after sentence insertions. On the same 250,120 question-version pairs with checkable reference locations, exact support increased from 75.40% at the published locations to 88.58% after locating the old reference text. The predictions were identical. A quotation can survive while new surrounding words contradict it.

**A fresh read after an insertion.** Without the previous evaluation article, [matching the training text and recognizing a likely opening sentence](evidence/LEAD.md) brought exact answers back from 79.45% to **86.45%** across all 20 versions. A training match alone achieved 86.31%. On 3,307 questions with entirely new supporting titles the gain over reading the whole text was only 0.31 points [−0.13, 0.77]. The reader can skip a true correction just as easily as a distraction.

## Did a different question actually cost less?

**Yes, against restarting the same reader.** We measured [10,000 pairs of different questions](evidence/SECOND.md) on the same supplied articles. No follow-up matched any original wording after normalizing case and spacing. The reader reused an earlier quoted fact 9,578 times. Exact answers rose from 90.89% fresh to 93.00% with reuse. The second service took 3.92 seconds versus 20.85 seconds. Including both turns and loading changed the **5.32×** advantage to **1.40×**.

A cheaper four-option reader also knew how to reuse earlier work. It reached 92.49% and took 15.77 seconds for both turns including loading versus 42.31 seconds for the main system. Its own improvement over restarting was 2.51× on the second turn and 1.35× overall. The equally equipped local model had virtually the same second-turn cost as the main flow. The gain came primarily from saving the intermediate facts and checking what the follow-up asks.

## Can we tell a paraphrase from a new request?

On [435 original questions](evidence/ECHO.md) with both kinds of follow-up, checking the requested operation and using stored facts reached **87.49% exact**, against 70.86% for starting again, 76.65% with a duplicate-question classifier and 86.75% for a local model given our operation check. Each original contributed half its weight to the change of meaning and half to its rewordings. This is a new mixed comparison on previously examined public data.

The clearest warning came from ten changed questions the reader could not interpret. It copied the old answer and **all ten were wrong**. The copying rule worked on many unresolved paraphrases because the two sources of questions had recognizably different styles. That is a poor basis for trusting automatic reuse in a real conversation.

## Can we discard the writer after it has read an article?

For **a fixed set of 34 properties**, yes. We processed 45,940 distinct source articles, retained the highest-scoring phrase for every property and removed all attention states and learned weights from the read path. The [compact index](evidence/ARCHIVE.md) reproduced every one of **1,561,960** positions. It added 1,103,588 bytes to 12,280,315 bytes of indexed source. On the 45,288 articles absent from the encoding fit, the overhead was 8.97%. The compact version took 1.58 seconds per 10,000 random lookups. A larger table took 0.97 seconds. Responding to an unrestricted question needs additional computation.

**The failure is serious.** The writer proposed a phrase even when a fact was absent. In the [offline demonstration](evidence/ARCHIVE.md#1-try-it-without-any-model) it selected the same name when told a filmmaker directed a film and when told she did **not**. A narrow wording check withheld that answer, at the cost of missing some valid credits. Our [next test](ABSENCE.md) introduces an empty path in the equation so abstention can compete directly with an answer. It includes a public benchmark of unknown relationships and a separate test of known property names.

## Can the reader tell whether an answer is present?

[Testing actual negative examples](evidence/ABSENCE.md) changed the result. Among 5,479 negative cases with known properties, false answers fell from 5,473 to 507. With the new training objective, the recurrent reader scored 82.16 F1, 2.77 points above its local control [1.81, 3.74]. A model trained to return one span scored 83.20. The field helps relative to the local control. The more elaborate training objective has yet to earn its keep on the typical question.

When the requested relationship was **unseen during fitting**, our joint reader scored **66.06** F1 on ten complete [Levy et al.](https://aclanthology.org/K17-1034/) folds. The independent single-span model tied it at 66.05. Both exceeded the [published 58.9](https://aclanthology.org/2023.eacl-main.224.pdf#page=7) with supplied questions in [every fold](results/absence_landmark.csv). The official evaluator verified our results. We could check the published scores, but could not establish that the authors used identical test files. The 120,000 occurrences include 52,009 unique inputs. Giving each exactly one vote produced 67.49 F1 for the primary reader. The question-independent article writer managed **38.50**. Replacing the complete joint model with a fixed memory therefore remains a major barrier.

[Reading adaptively](evidence/EXITS.md) bought a significant advantage in the middle. At four layers a flow readout beat a linear head by **10.85** points, at eight by 2.48. Under a strict budget of half of full token-layer work it reached 59.61 F1, **6.25** points above the best question-independent mixture at the same work [5.09, 7.06]. The loss of 6.45 points against reading all twelve layers is too large. Giving one span even when several are available helps the average, while reducing F1 on the 1,434 multi-value cases from 17.64 to 3.64. This is a risk for any zoom rule that always returns the shortest plausible answer.

Would saving earlier answers help? At half work, a chooser with the reference answers could select a quote or abstain and reach 82.43 F1 on a [new schedule](evidence/RECALL.md). Using real information, the fitted choice reached only 59.46. Generating a better candidate and knowing when to rely on it are two separate problems.


## Can we vary how many quotations to show without rereading?

**Yes.** For disjoint quotations, [one linear pass](evidence/RATES.md) finds the price at which each opening and closing enters the optimal answer. The compiled solution agreed with the ordinary calculation for **1,313,900** request and price combinations. An important exception concerns words between the boundaries. A quotation can split and lose a word in the middle. At nine fixed prices this happened on 7,906 of 120,000 open requests. A second field preserves those words as context.

On the [larger timing study](evidence/RATES.md#time-to-change-the-price-257-times), all nine methods agreed on **30,840,000** combinations. With the neural scores already computed, the general tree took 359 ms for all 257 prices and 120,000 requests, against 5,607 ms for repeated direct solves and **172 ms** for a shortcut recognizing single quotations. At 16,777,216 simulated positions, compiling all rates took 137–352 ms. These measurements cover the quotation algorithm.

Changing the price lifted mean F1 from 66.06 to **66.67** while complete answers on **1,434** multiple-value questions fell from **241 to 57**. Selecting a single span every time the original reader agreed to answer scored 66.69. A [learned selector](evidence/PLURAL.md) found 105 complete lists at 66.55 F1. Giving list completeness four times the weight found 244 at 66.24 F1. This also increased incorrect replies with several spans from 1,302 to 2,337.

**Where did the missing names go?** Of those 1,434 requests, the original reader refused 243. For another 325 there was no complete answer in the menu it produced. The remaining **866** could have been answered from what was already there. Choosing the closest number of quotations if told the true number of values recovered 829. That information is unavailable to the reader. These are matches under the benchmark's normalized word-set rule, which ignores order.

## Can we turn all of a document's claims into a consistent view?

A [test on 500 held-out articles](evidence/EDGES.md) exposed the limits of the [offline sentence reader](output/Vectorai-Quotations.html). For 21 shared properties, the two entities in a true claim appeared together in only 2,881 of 5,949 cases. The calibrated sentence reader achieved 10.43 F1 with every aligned mention available. A document model trained for this task scored 82.53 on those properties. The one-sentence model cannot substitute for it.

On all 96 properties the document field stored a value at each possible claim. We required linked replies to be shown together whenever one implied the other by the training convention. The short view reached **95.77% precision and 50.52% recall**. At the middle setting those became 81.84% and 76.07%. Review reached 70.27% and 84.38%. All three are read from the same record. More facts were found, with more false claims.

The middle view eliminated 128 missing implications and achieved **78.85 F1**, above 77.80 for the released reader but close to 78.81 with the same calibrated scores and independent decisions. Simpler propagation with entity types reached 79.04. A [published system](https://aclanthology.org/2026.acl-long.1603.pdf#page=6) reports 82.13. Our reader receives the correct entity clusters. It has not solved entity identification or established the truth of every link.

## Can we predict what changes when a sentence disappears?

On [3,947 single-sentence removals](evidence/OCCLUSION.md), copying the existing claims scored 96.21 F1 on the final answers while missing every change. Choosing 1,973 requests to read again gave **90.83 F1 on the changes themselves**. The field recovered 85.73% of actual changes. A simpler policy using only attention mass alongside other document features reached 90.73 F1. Even with perfect allocation the field's provisional answers limited recall to 95.48% at this budget.

A [fresh run from the 500 articles](evidence/OCCLUSION.md#how-long-did-it-actually-take) took 306.20 seconds for the field, 298.12 for a plain learned predictor and 521.33 to recompute every answer. A selective classifier replay reached 91.54 F1 at 322.17 seconds. The field's **1.70×** speed ratio against full includes preparing the original documents and returning the actual claims. The 1.97× ratio after preparation excludes 72.96 seconds of source and field construction.

A related check concerned 2,254 true claims with usable human evidence labels. A predictor trained only to foresee model changes put an annotated sentence first **82.30%** of the time. Raw attention reached 69.34%, the actual score change 71.30% and a simpler learned predictor 83.36%. The sentence that most changes a model's answer need not be the best citation.

## How much did those 10,000 questions cost?

On a [fresh service run](evidence/ABSENCE-COST.md) with unfamiliar relationships, loading and reading took **52.22 seconds** at full depth and 28.99 at a strict half allowance. Answer F1 on these 10,000 distinct first-fold requests fell from 69.83 to 64.97. Even at seven eighths of the work it was 1.0104 points below full. Reusing the small article field took 2.11 seconds, with a much larger loss to 38.43 F1.

On the same requests, [six-layer training and two more timing passes](evidence/HALF.md#time-to-answer-a-different-question-on-every-call) produced 60.65 F1 in 26.70 seconds. Adaptive reading reached 64.97 in 29.07 seconds. The cheapest reader meeting both quality targets still cost 51.97 seconds. Every reply and its coordinates matched in both orders.

When the inventory was fixed, a compact table reproduced **all 245,300** decisions of a writer supporting 25 properties. It added 112,353 compressed bytes to the source. Reading 10,000 answers after loading and expanding took 8.21 milliseconds. Including preparation and loading, this became **1.58 seconds**, close to the 1.64 seconds of a direct single-phrase model. There were 9,812 different sources in those 10,000 requests. A very cheap subsequent question matters most when somebody actually returns.

At [three different questions per source](evidence/DENSITY.md), the compact reader took 1.584 seconds including preparation versus 4.222 seconds to recompute. At all 25 properties it took 1.949 seconds versus 34.278, a **17.59×** gain. The strongest comparison allowed to retain the text of the replies took **1.701 seconds**. All six systems produced identical serialized output across 245,300 distinct calls. Only the first 10,000 have independent labels.

## Can I start with a new book and no existing model?

The [source-only writer](evidence/PORTABLE.md) compiled all 17 volumes without learned weights. Every one of the 1,401 supplied chapter views retained the relevant parent sentences within budget when the reader explicitly protected the chapter limit. In an initial check I supplied the order but omitted that limit. One 640-word view exceeded its four chapters' joint capacity. The corrected reader withheld 41 words there.

On 949 synopsis queries the source index reached **90.54%** chapter accuracy, averaged equally by title, versus 91.97% for the trained alternative. For the first 24 words alone it reached 54.02% versus 51.68%. Its overviews scored about two ROUGE-L points below the learned writer. Switching its graph diffusion on or off had little effect on that gap.

## Where did another read help?

On 10,901 duplicate-question searches on nine forums, [reading titles first](results/forum_b_full_diff.csv) scored 32.31 nDCG@10 at half the token allowance of 16 full reviews. A new [follow-up](results/access_diff.csv) let any of the first 32 posts compete for that allowance. The gradient policy reached 35.57, compared with 35.48 for the 16-full default, 35.53 for the strongest mixture of fixed plans at its token price and 35.76 for the selected direct alternative. The adjusted intervals on all three differences include zero. This follow-up reused the same communities. The benefit over the earlier title reader is credible on this set. A benefit over the best simpler buyer is unproven.

## Did a model actually draw a useful field?

Yes, in a restricted sense. A [small neural network](evidence/BRUSH.md) took the coefficients of a specified equation for 32 possible purchases. In one pass it produced every coefficient of a curve predicting how the benefit of reading each post changes as other posts are read. The field can be sampled at arbitrary resolution or integrated analytically. In the [latest comparison](results/harmonic_clock.csv), integration including field generation took **0.213 seconds** on 10,901 queries, versus 0.753 for our fastest exact integration. It changed 83 top results. The equations were for **where to look next**, with a fixed set of possible responses.

In the [live service](evidence/FORUM.md), this approach scored 35.64 on the ranking measure, against 35.37 for a model trained only to predict the integral. The benefit in points was +0.265 [0.145, 0.390]. The simpler rule using only the initial probabilities scored 35.65. Including search, the field took **251.38 seconds** against 408.12 for 16 full reviews and 251.21 for the simple rule. Including construction too, those times became 928.98, 1,085.70 and 928.81 seconds.

A different initial index built with BGE-small reached **37.74** before any review, with 64.09 seconds of search if the collection was ready. It took 14,890.77 seconds to prepare on the CPU. The number of new questions per collection update can reverse which system looks most attractive.

## What if one question is used thousands of times?

Using an [exact compiled index](SUBVIEW-WINDOWS-FIT.md), scoring 16,384 different long excerpts for each of 152 known questions took 0.64 seconds including construction, versus 1.95 seconds for the best of three direct matchers chosen in hindsight per request. The [3.06× timing ratio](results/window_diff_books.csv) fell below one at 1,000 long excerpts or even 16,384 short ones. Every score agreed. These queries ask **how many words occur in the same order**. On the 19 novels, optimizing that match across all widths recovered only 6.06% of required evidence on average at the four tested limits. The learned paragraph field with the same one-window restriction recovered 41.81%. Speeding up the wrong objective can leave almost all the evidence invisible.

## How much work protects an unfamiliar batch?

The first audit asks for at most 1% failed winning addresses in a fixed collection with 95% confidence over a fresh random sample. It uses no test answer key. Sampled questions are fully checked and charged. Mean work below is calculated over **all** assignments of that sample. The guarantee is separate for each row in the table. The timing of a complete neural service is a different measurement.

| Collection | Questions | Reads per question | Saving factor against eight | Mean answer F1 |
|---|---:|---:|---:|---:|
| [DROP](results/witness_scores_DROP.csv) | 1,260 | 5.41 | 1.48× | 27.99 |
| [DuoRC](results/witness_scores_DuoRC.ParaphraseRC.csv) | 1,499 | 5.26 | 1.52× | 48.10 |
| [RACE](results/witness_scores_RACE.csv) | 646 | 5.64 | 1.42× | 34.58 |
| [RelationExtraction](results/witness_scores_RelationExtraction.csv) | 2,122 | 2.44 | 3.28× | 82.06 |
| **Pooled, first four transfer tasks** | **5,527** | **4.25** | **1.88×** | **54.98** |
| [Supplementary TriviaQA-web](results/witness_scores_TriviaQA-web.csv) | 7,785 | 4.99 | 1.60× | 63.53 |
| [Supplementary SearchQA](results/witness_scores_SearchQA.csv) | 16,979 | 5.48 | 1.46× | 36.90 |
| [Ordinary SQuAD, previously seen](results/witness_scores_test.csv) | 10,570 | 2.55 | 3.14× | 83.51 |
| [AdversarialQA, previously seen](results/witness_scores_adv.csv) | 3,000 | 5.59 | 1.43× | 25.00 |

The four transfer collections required 915 input tokens per question versus 1,462 for eight reads, a 1.60× work ratio. Preserving three winners jointly, even just at the initial setting, generally required almost eight reads. A reader that is wrong can remain wrong with very high confidence. Compare [what was fixed](WITNESS-FIT.md), [what was actually read in one random replay](results/witness_replay_DROP.csv) and [the sample distribution](results/witness_draw_DROP.csv).

**A failure in the recorded run.** On [DROP](results/witness_replay_DROP.csv) that first survey led to 14 different winning addresses even though the cap was 12. The chance of a violation before drawing this particular sample was [4.94%](results/witness_draw_DROP.csv). The guarantee describes a sampling procedure. It cannot certify every realized batch. Trying a [learned estimate of the value of continuing](evidence/CONTINUATION.md) increased the average price from 4.99 to 5.56 reads on TriviaQA-web and from 5.48 to 5.82 on SearchQA. A theoretically optimal strategy needs information that our trained predictor lacked.

## Did the audit actually save time?

**On a live 10,000-question batch**, a [direct neural priority](evidence/SURVEY.md) took 93.21 seconds including the index, versus 283.82 for all eight checks. It preserved 9,912 of 10,000 winning addresses. F1 changed by +0.052 points [−0.066, +0.170]. A two-round competitor took 94.51 seconds, kept four more winners and scored slightly higher against the human references. That reduces the 3.04× gain to 1.014× in one run.

One audited method exceeded the 100-change allowance, with **176** changes. All fixed-shape response checks passed. The survey bounds how often this can happen for each frozen policy. Choosing a favorite policy after examining the scores is outside that protection. The field method for every winning address across a range of prices finished in 107.76 seconds, 1.04× faster than a direct price rule with fewer omissions.

## Can I choose the precision after looking at the results?

Yes, for agreement with a fixed exhaustive reader. On each of eight queues, using separate 95% checks for each setting gave a **14.54% to 15.26%** chance that some setting failed. A [joint calculation](evidence/SLIDER.md) counts the samples that would first violate any limit. It brought the risk below 5% for every individual queue, with each guarantee covering all settings in that queue. It used 2.17% to 5.42% fewer reads than a more conservative correction for multiple checks. Only two queues averaged fewer than four reads across the requested levels.

For [16,979 SearchQA questions](results/slider_curve_test.csv), 680 integer caps on errors gave just nine distinct reading depths. Tightening the limit from 5% to 1% required 3.66 to 5.62 reads per question on average. Answer F1 remained close to 36.9. The 1% limit also bounds the drift in mean per-answer F1 from the exhaustive reader by one point whenever the guarantee holds. A small subgroup can still suffer a large loss.

Across 43,861 questions, moving through the supported settings in [the recorded replays](results/slider_service_test.csv) purchased 222,339 separate passage replies. Switching every slider back purchased **zero** more. Finishing all eight on every question required another 128,549. The experiment reused immutable observations, so it measured work in passage calls. A direct reader can cache those calls too.

## Does a fast writer return the same evidence?

A [same-device test](evidence/CONTEXT.md) over 1,953 requests made the 96-check model **4.93× faster** than the 400M model when the books were ready. It was **2.96× faster** including indexing. At 1,024 words it showed every required passage on 43.11% of questions averaged across the 19 eligible books, versus 42.75%. An eight-check alternative was cheaper again and within one point of the 400M reader on both quality measures. In four-source cases the 96-check model reached just 2.71% completion at this word limit.

Rebuilding the earlier CPU representations reproduced all 440 audited single displays. Moving the writer to 16-bit GPU arithmetic changed 216, and 32-bit changed 51. Even the latter kept all 440 top-eight candidate sets. A reproducible citation requires the original source and versioned coordinates. A near-perfect cosine score on input vectors cannot guarantee it.

## Remaining bottlenecks in priority order

1. **Scientific.** Resolution has three meanings. A finer numerical grid estimates an equation more accurately. A larger evidence set can admit a missing source. A longer explanation can preserve a qualification. Raising the first does not force the other two. Our [large-scale field tests](evidence/CLOCK.md) exploit change points to avoid billions of redundant evaluations. Our [learned continuation test](evidence/CONTINUATION.md) lost to simpler policies on both large transfers. Predicting the value of unseen evidence remains unresolved.
2. **Architectural.** A lost dependency can be impossible to retrieve from the shortlist. At the other extreme, verifying every plausible alternative defeats the saving. Keep source addresses, optimize for groups of complementary passages, and separate a verified answer from an expandable list of supporting or conflicting evidence. [The admission test](evidence/ADMISSIONS.md) quantifies the best possible result even when a planner is told the answers.
3. **Engineering.** Count index construction, neural encoding, ranking, irregular batches, the cost of the audit and final decoding. Measure first use, warm new questions and slider changes separately. Numerical precision can change decisions at ties. [The timing report](evidence/SERVICE.md) and [the field service](evidence/PRICE.md) show which costs eventually dominate.

**Decision.** Pursue a source-linked reader whose stopping policy can be checked. Retain the equation where it supplies a reusable solution, identifies a change of answer or certifies how much detail is sufficient. An unrestricted promise of arbitrary-precision book reconstruction, a twofold advantage over every competitive system and a general state-of-the-art claim remain unsupported.
