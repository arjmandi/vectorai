# What Vectorai can do today

**18 December 2026 · Research checkpoint**  
[Try two levels of the same question](output/Vectorai-Zoom.html) · [Explore a learned field](output/Vectorai-Field.html) · [Try your own sentence](output/Vectorai-Quotations.html) · [Test all sixteen views](output/Vectorai-Passages.html) · [Short PDF](output/pdf/Vectorai-Checkpoint.pdf) · [Full research PDF](output/pdf/Vectorai-Research.pdf) · [Results and remaining questions](STATUS.md) · [Mechanism](README.md#1--what-is-actually-encoded) · [Evaluation criteria](PROTOCOL.md)

[Latest results and what changed](LATEST.md) · [Acceptance tests](GOALS-UPDATE.md) · [Remaining work](GAPS.md)

A reader can move from a claim to its supporting passages and then to the original pages without running the original model again. We have demonstrated this on complete books. **We have yet to demonstrate that one AI-generated field replaces the book or that a higher numerical resolution reliably gives a better answer.**

[How the design works](DESIGN.md) explains what the equation stores, where the second AI enters, why increasing resolution eventually stops helping and how many requests justify the cost. The [local guide](CATALOG.md) shows how to prepare your own book without a model download.

**The strongest test of the original design so far** used [86 whole stories and 1,552 new questions](evidence/HORIZON.md). Expanding the stored keys eightfold raised accuracy from 52.06% to 60.95%. It repaired 205 answers and spoiled 67. The full model reached 68.43%. A separate adaptive computation kept 1,547 of 1,552 original choices and saved only 2.64% of total time. The 192-key writer shrank memory 28.31× but gave up 151 correct answers and took longer overall. For these books, more stored information helps. A better question reader remains essential.

## What we built

1. **Write once.** Keep reversible text and source positions. Predict importance and links between pieces. We also [tested representations of actual transformer attention](../bookfield/README.md). Their weights alone cannot recover the words.
2. **Ask a new question.** A model estimates which sources matter and which extra reads could change the answer. One equation accumulates credit for each passage. Another models how finding one source directs us to its partner. Where a direct solution exists, we compare it with drawing or sampling the field.
3. **Zoom on that answer.** Spend a reading budget on linked excerpts. Expand them without deleting previous evidence. Changing the word allowance, refining the numerical solution and asking the model for another observation are three distinct operations.

## How much does a larger view buy?

In the [60-book test](evidence/GUTEN.md) 675 of 1,800 questions had a complete supporting phrase in 48 words. Expanding those same views to 112 words added 282 more, and at 224 words another 169. Every word was preserved. The reader beat the selected fixed focus by 1.35 percentage points on average [0.57, 2.15]. A [second test on the same books](evidence/BIND.md) found that showing several short excerpts helped even after charging for every address. Starting with the largest and shortening it was at least as competitive as our price field.

The [cost of deciding where to look](evidence/GUTEN-INSPECTION.md) is nearly minimal for the bounded score we chose. In the [actual service](evidence/GUTEN-LIVE.md), the method was 3.72× faster than running that score everywhere, and 1.08× faster than the quickest qualifying fixed reader. Setting the right comparator changes the decision. For the next speed gain, acquiring a score has to get cheaper or the proof must require less information.

We then [removed the requirement to know exact scores](evidence/VETO.md). Even with the best possible observation order, proving that no remaining reply could change the words cost at least 95.47% of the earlier adaptive input. We therefore tested a cheap estimate for each unread region.

A [separate comparison on 29 new articles](evidence/VANTAGE.md) is the strongest evidence for shortening the model. A vote at layer 28 gave **446 correct answers out of 534**, compared with **431** for all 36 layers. The gain was 2.81 points [0.56, 5.09]. Preparing and using the smaller article memory took 459 seconds versus 592. Raw predictions at 28 were about as fast and got 431 right. The benefit is 15 additional right answers at that depth. This test asks for a choice among four letters.

The [new mixed forecast](evidence/DEFER.md) cut joint input from 1,609,839 to 698,283, retaining complete supporting phrases in 2,713 of 5,400 views versus 2,736. It achieved 2.31× against our earlier adaptive reader, 1.61× against a fixed reader permitted the same evidence loss. These are input counts. The observed one-point quality tolerance remains uncertain across books.

In [live delivery](evidence/DEFER-LIVE.md) the two-round alternative handled 1,800 questions in **27.82 seconds**. It returned 2,725 complete phrases, 41 more than the fastest qualifying fixed reader in 35.15 seconds. That is a 1.26× advantage, falling to 1.002× after common book preparation. Reading one passage at a time used fewer tokens but took 229 extra batches. No amount of reuse alone gets this design to 2×.

Can we avoid the initial book model? [Faster word-based search](evidence/SPARSE.md) alone left too little evidence. The [chosen system](evidence/SPARSE-VIEWS.md) obtained 2,552 of the 2,682 required complete phrases. Even selecting the best of 195 policies with hindsight left 69 missing. Running the [existing contextual writer on the GPU](evidence/SPARSE-WRITE.md) reduced its 60-book encoding time from 3,721 seconds to 464, strengthening the comparison every replacement must beat.

[Repeating the deliveries with that faster writer](evidence/SPARSE-LIVE.md) retained the quality gain. Two rounds found 2,728 complete matches in 28.08 seconds, 43 more than four reads in 34.99 seconds. The estimated time advantage was **1.25×** [1.06, 1.61] on prepared books and **1.014×** including preparation. At that quality, another 10.59 seconds must come out of the prepared service. The index of possible phrases occupied 314 MB across the 60 books, over three times the size of the vectors.

[Two bits at each word boundary](evidence/PUNCT.md), plus a few counts, proved sufficient to reconstruct every candidate interval. This reduced the entire index from **583 to 271 MB** on 60 books without changing any of the 93.88 million checked entries in the phrase model’s inputs. It preserves where a quotation may start and stop. We still keep the actual words.

We also [projected the question before solving the field](evidence/RADIAL.md). This exactly preserved the static model’s rankings. The resulting [reader](evidence/RADIAL-VIEWS.md) obtained 2,661 of the 2,682 required complete quotations while spending over twice the joint model input of the earlier contextual two-round reader. The largest shortfall was at the broadest view.

[Encoding one passage at a time](evidence/POOL.md) gave us directions at two scales from the same model call. The [chosen adaptive reader](evidence/POOL-VIEWS.md) used 679,227 input tokens for 2,717 complete matches. At three reads per question this memory cost 839,384 tokens and gave 2,683 matches. A fixed mixture could meet the earlier quality requirement with only 4.8% more input than the adaptive reader. The gap between these comparisons is why we measure preparation and repeat requests separately.

In the [live 30-service comparison](evidence/POOL-LIVE.md) the one-pass reader cut total time from **501.88 to 125.47 seconds** for the first 30 questions per book versus the previous two-round service. It gave up 11 complete matches. On prepared books it used 27.73 seconds versus 28.33 with three fixed reads using the same new memory. A [faster implementation](evidence/SPRUCE.md) cut the time outside the neural models by 4.03× in replay with the same words. Whether that changes the cost of adaptive reading depends on how much the fixed alternatives save too.

We tested [spatial resolution separately from numerical precision](evidence/GROVE-VIEWS.md). Without extra neural reads, splitting each region into eight cells instead of one corrected 89 excerpts and spoiled 64. With every neural read it corrected 53 and spoiled 59. [Four correction layers](evidence/GROVE.md) recovered the same best cell as half precision on 96.01% of requests. The older reader could omit these extra cells and still match the best fitted version within one success when all 32 regions were read.

We found a [lossless way to fetch more precision](evidence/WILLOW.md) only for cells still capable of winning. All 57,600 choices agreed with a direct scan while inspecting 31.3% of the data. The selective calculation was 11.74× slower than a vectorized scan in memory. This is useful only when the cost of moving the values outweighs the extra calculation.

In the [new delivery test](evidence/SPRUCE-LIVE.md), both adaptive and fixed readers gained from faster search. The two-round reader went from **26.48 to 18.70 seconds** with identical text. Fixed three took 20.33 seconds, leaving only a 1.09× adaptive advantage. At 15.97 seconds the network calls alone exceed the 10.17-second target. Among [twelve smaller networks](evidence/BIRCH.md) none cleared the quality floor. The [controlled swap](evidence/BIRCH-CROSS.md) explains why we must keep the strongest earlier reader in these comparisons. Refitting on numerically different versions of the same replies moved hundreds of excerpts.

The [new live test of the smaller networks](evidence/BIRCH-LIVE.md) compared 60 services. At identical purchases the eight-layer reader saved 7.66 seconds and gave up 84 complete quotations. Reducing the number of twelve-layer calls did better on both measures. The earlier two-round service found 2,713 complete quotations in 18.85 seconds against 2,651 in 23.69.

Putting [a value on each possible reply](evidence/CEDAR.md) reduced the earlier two-round neural input by 15.5% for twelve fewer successes. On 5,400 excerpts it found 2,701 complete quotations. Giving the same reading counts to random questions in each book would average 2,629.5. A competing mix of fixed policies on the same memory at the same token cost could reach 2,645.4. The gain against a larger set of fixed readers at the same neural arithmetic was uncertain. Increasing the planner’s resolution from eight bins to 128 added only two successes.

We found [a faster solution for the planner](evidence/ALDER.md). At 128 possible outcomes per reply it made the same 3,600 choices in **6.11 milliseconds** versus 60.14 by an exact merge. At 4,096 it was 228× faster. No additional quotation appeared above 128, even with a continuous model. [Learning directly from the effect of past replies](evidence/LARCH.md) led to seven purchases for every question. That plan recovered 2,746 complete quotations and could be delivered with a fixed reading budget.

**Question depth depends on the material.** In a [transfer test on 31 articles](evidence/ELM.md), the earlier layer-28 vote scored 385 of 509 against 395 for the full model. A single forecast scored 391 in 449 seconds including preparation, versus 580 seconds for the full model. Selecting just twelve positions after layer 24 by their differential effect did worse than attention, 382 versus 387, at about the same cost. The next design needs to save work in the early layers while preserving the information used in difficult questions.

**Adaptive reading improved on the same book memory.** A new [30-service timing trial](evidence/CEDAR-LIVE.md) found 2,701 matches in 16.54 seconds with two reading decisions. Three fixed reads found 2,684 in 20.29 seconds. At the same expected price, the best mixture of fixed reading counts would deliver 49 fewer matches [0.32, 1.42 percentage points]. At 128 bins or continuous resolution the planner delivered the same 2,703 matches. The model calls alone took longer than the 10.14-second target.

[On 1,044 scientific papers](evidence/HICKORY.md), training the model to score complete expansion paths preserved all prior words. It scored 32.63 versus 32.71 for separate losses, with no reliable benefit. The best compatible choice given the references scored 36.73. There is still room to improve what the reader predicts.

[Planning the work at each word](evidence/OAK.md) can be very cheap once we know what the word is worth. We proved an efficient calculation of the optimum at every budget for fixed depth and additive scores. Sometimes the best use of twice as much work starts over. We can keep the earlier quotation visible even when the internal plan changes.

[Parallel work on the same passages](evidence/FIR.md) reproduced every recorded value and took 2.54 seconds versus 3.19 for 2,048 questions. This speeds up the common preparation step. Competing readers can use it too.

The [whole-reader derivative](evidence/ROWAN.md) helped identify context words. Keeping half the passage reproduced 1,639 of 2,048 full-reader answers versus 1,505 for matched attention. A window using the teacher's answer reproduced 1,709. The teacher had to run first. This result gives a training signal but no serving gain.

[Testing 2,048 levels](evidence/REDWOOD.md) showed why we recheck controls. The original comparison lost 45 of 64 attempts on deep graphs to floating-point errors. A more stable calculation reversed the finding on all four graphs. Both methods covered many possible paths without listing them.

[Keeping the original groups of 4,096 wordpieces](evidence/CYPRESS.md) restored every value while overlapping the other jobs. A second collection of 2,053 requests took 2.01 seconds to prepare versus 3.33. Both comparisons still have to pay for deciding and reading.

[The smaller predictor](evidence/MAPLE.md) retained the original answer 62 more times than predicted attention when keeping half the paragraph on 2,048 controlled pairs. The 3.03-point difference [1.44, 4.76] came from retaining useful context. Using influence alone did as well. This still leaves passage search and comparison with human answers open.

[Two records](evidence/WALNUT.md) can agree on the frequency of every individual word and disagree on whether an apple is red. At up to 30 words, storing all pair relations reduces the best worst-case error for expected intersection over union from 8.58 points to 1.47. For triples the error falls to 0.253. These are sharp bounds when at least 60 vocabulary words are available. They apply to one predicted distribution, and the number of possible stored interactions grows quickly.

[On actual quotations](evidence/ACORN.md), the exact reduction in independent coordinates was just 1.20× against already merged word bags. A pair of endpoint scores at every position is much smaller but cannot express arbitrary joint distributions. A universal word field is expensive for a problem that may only require a few particular queries.

[Testing against human answers](evidence/PINE.md) confirmed a gain at one quarter of passage work. The influence method scored 85.52 F1, versus 81.82 for attention with the same layer counts and 80.91 for a contiguous window. The full model's 89.20 remains out of reach at this cost. The added benefit of the heat equation was uncertain.

[The stopping rule](evidence/OLIVE.md) proves which answer maximizes expected word overlap from its probability and the lengths of its rivals alone in some cases. At length cap 30 the 79.19% general cutoff can fall to 50.82% for a single word against 30-word alternatives. Apply it only when the test succeeds, and score the full distribution otherwise.

[Shortening each purchased verification](evidence/PEAR.md) saved 34.6% of layer work in a development replay, at 83.90 F1 against an 85.15 floor. [The endpoint diagnostic](evidence/ASH.md) shows that in four out of five disagreements both original endpoints remained available. The context changed around them.

[Expected word overlap](evidence/PLUM.md) gave no reliable answer gain. The sharper proof skipped 88.8% of final maximizations while preserving all 10,240 decisions. The prepared decoder still needed 700 milliseconds versus 215 for the ordinary endpoint rule. Getting rid of the all-interval tables would matter more than a finer set of probabilities.

[A sharper proof](evidence/LIME.md) considers how many of the proposed words occur in the alternatives. In 1,024 constructed examples this settled 618 decisions versus 385 using only the proposal probability and lengths. It remains a statement about the given model.

[The compact index](evidence/BEECH.md) reduced preparation by 81.6× and the exact expected word decision by 4.65× at identical addresses. The sharper stop avoided 9,904 of 10,240 full searches, leaving 151 milliseconds versus 28 for the ordinary endpoint rule. It has no effect on the preceding neural work.

[A single attention head](evidence/CHESTNUT.md) has a computable best worst-case rule for mixing live and stored context. Its weight can go **up** when the allowed value error grows. This requires a credible range for the errors and the original attention share for that group. It supplies no end-to-end guarantee by itself.

[Using stored passage context](evidence/ASPEN.md) gained 2.24 points over dropping words with the unmodified reader. The adapted reader beat the stored version by 3.57 points without storing those 5.60 GB. The time to compute the stored messages still matters.

[A word can send a final message before leaving](evidence/POPLAR.md) without a stored passage cache. This improved the quarter reader by 1.39 answer points. One wider option met the observed accuracy and unpadded work thresholds. Padding, transfer and timing remain open.

[Training on valid intervals](evidence/LAUREL.md) had no reliable advantage over the original objective or stopping earlier. Keep the starting weights for timing.

[Grouping the same positions](evidence/SEQUOIA.md) saves most of the excess arithmetic. Compact dense rows at seven sixteenths reach 48.62% of a similarly optimized full reader. Measure the cost of the transfers next.

[The capacity proof](evidence/TEAK.md) settles the half-work question for groups of 32. The rectangular schedule passes by only 0.0155 percentage points, before charging for planning and moving states.

[Timing the actual word selector and reader](evidence/HEMLOCK.md) yielded 1.67× with prepared codes against full reading. The 4.16 seconds include 3.76 for executing and moving reader states, already above the 3.47-second total target. It costs another 1.59 seconds to prepare selector inputs from stored features on that split.

## What changed after the first timed book reader?

The [dated timeline](LATEST.md) separates 25 subsequent studies and the latest measurements. [At short widths](evidence/DAHLIA.md), the four full paragraphs rarely fit. A better question for very short displays is which exact words preserve the answer and its qualifications. Keep measuring full-set recovery separately. [A controlled scoring experiment](evidence/WISTERIA.md) and [a sampling limit for attention](evidence/JASMINE.md) separate two other causes of apparent gains, changes in the evaluator and changes in numerical resolution.

## Is the search for nested evidence the main obstacle?

[An exact comparison](evidence/AZALEA.md) reached a certified optimum for 1,796 of 1,800 forecasts while losing to the strongest per-width alternatives. [At the shortest width](evidence/CAMELLIA.md), the reader completely missed the relevant positions on 376 of the 485 affordable failures. Only one could be repaired by adding a single missing reference word before accounting for protection and spare capacity. Keep the optimizer as a control. Improve estimation of which words answer the question. Test the question's likelihood given the text, actual generated answers, and how each claim is supported. Preserve previous positions and detected negation in every primary reading.

## Ask where resolution matters

Even perfect knowledge of whether a two-word grid interval contains a complete quotation leaves the [reader ranking uncertain](evidence/ANEMONE.md). Sharing the same unknown quotation across all six screens rules out many inconsistent interpretations. [Targeted checks](evidence/ASTER.md) recover every actual difference without locating the quotation, but neither tested lookahead policy beat longest first. A proof for an ideal containment query identifies which information matters. To know its value in service we must pay a real reader to estimate it and measure its errors.

## What separates a reliable excerpt from a reliable answer?

[Our best controlled repair](evidence/HYACINTH.md) changed 0 of 216 fully correct yes/no pairs to 216 of 216 when we queried which of two people acted. Two direct questions about the people did equally well. The assumption that one of two named people acted made this possible. On human-written passages the rule never activated. [Adding derivatives of the question likelihood](evidence/MAGNOLIA.md) and [learning the value of earlier replies](evidence/LILY.md) did not beat the strongest matched alternatives. [Forecast-guided checking](evidence/VIOLET.md) reduced ideal observations but cost more processor time.

## Stop optimizing the price of an ideal verdict

On the exact signed differences, the [multi-excerpt minima](evidence/CROCUS.md) and [achieved controls](evidence/ZINNIA.md) rule out twofold savings on all three registered prices. Distinguish this proof from direct answer inference. On the [human-written negation test](evidence/LILAC.md) the two-person rule never applies. Prioritize extracting answer-relevant evidence under unrestricted questions, including cases where a full passage already fits.

## Evaluate the final decision after reconciling predictions

[Consistent probabilities](evidence/GARDENIA.md) yielded a smaller cumulative error for every request. The highest-ranked location was nevertheless correct 58 fewer times than for a direct estimate. Retain the certificate and the signed control. Drop the additional 448,940 independent relevance calls from the service proposal.

## Which changes do we actually measure?

A correct causal mask protected each tested response against interventions on unrelated branches, but reordering attention still changed two decisions. [The replacement](evidence/PETAL.md) preserved every tested score. [Even with that precision](results/tulip_resolution.csv), interpolation from sentence ends and eight-word samples got 43 of 1,370 hidden judgments wrong. Keep numerical resolution, reader behavior and source truth separate.

## Can we reach the time goal by changing stopping alone?

[At the measured unit rates](evidence/RUE.md) the answer is no. The first reply needs to become more accurate, its shared preparation cheaper, or the paid corrections faster. Even perfect correction needs at least 4,558 calls. The budget permits 2,450 under the unchanged call price. With actual expensive replies the bound rises to 4,843.

## Stop using preference strength as evidence of relevance

[On papers](evidence/ORCHID.md), adding the derivative changed mean overlap by just +0.005 points over matched attention (−0.116 to +0.125). A reader may confidently select the wrong sentence. [An explicit two-label example](THEORY.md#944-confidence-can-move-in-exactly-the-wrong-direction-for-a-display) shows why even infinitely dense measurements of this confidence cannot recover the missing identity. Keep individual responses visible and test direct choices.

## Fit the reader's response separately from quotation location

[The 60-book answer test](evidence/FREESIA.md) found 625 questions whose F1 dropped on at least one increase in the budget. A [full search over existing choices](evidence/PEONY.md) gives room for 8.39 points of mean F1 under nesting and only another 0.90 by dropping it. The limit assumes a perfect chooser with the answers available. A real chooser must pay for its observations and compete with the best same-information decision at all widths.

## What must a better answer selector prove?

Keep the [direct selectors with equal observations](evidence/POPPY.md), [length-only and repetition controls](evidence/THYME.md) and [human-written edits](evidence/BLUEBELL.md). A larger answer overlap can coexist with fewer complete quotations and with systematic mistakes in scope. Count the price of generating each available answer. Pursue an observation for its ability to change the decision in a useful way. An [exact vote certificate](evidence/VERBENA.md) cannot halve current calls under the independent uncertainty class.

## What can a single word-overlap score hide?

Always show the original score and a [control that repeats the question](evidence/SALVIA.md), credited with no new information. A correct answer also needs the right additional words, source positions and relationships. [Reading overlapping alternatives](evidence/CRESS.md) on the same book predicted the unobserved score changes better than independence. It still lost the comparison with fixed budgets and their mixtures. New measurements should target the role each word plays in an answer.

## Separate the response signal from the decision

[TULIP](evidence/TULIP.md) exposed many genuine reversals between coarse observations. More samples did not reliably locate more supporting quotations. Keep the stronger raw-score direct controls, including backward selection. The fitted objective was already solved exactly on 1,797 of 1,800 questions. More search over that same forecast has little room. Test whether a predicted phrase actually answers the question, use the additional warning vocabulary and preserve the original denominators.

## Learn the answer separately from the support interval

[The fixed display test](evidence/DILL.md) suggests a different failure at 224 words from the one at 48. Moving to any earlier display with the reference key raises the attainable answer F1 by 4.85 points at 48 and 1.66 at 224. Selecting a better answer inside the existing final display could be worth as much as 29.58 points. These are ceilings. Test [word contributions](MARIGOLD.md) with the original 1,800 requests, exact source coordinates and generated and extractive controls.

## What does the new answer selector justify?

[Learning the value of the next answer word](evidence/MARIGOLD.md) buys 7.99 F1 points [7.13, 8.53] against prior choices, but the result is 0.49 points behind stronger direct controls. Seven measurements approximate a conditional score well enough that the selected policy has identical book totals to a full calculation. The equation cannot certify which word carries the right meaning. Keep exact human addresses and counterfactual answers as separate tests.

## Why keep the citation and the interpretation separate?

[In the complete books](evidence/CILANTRO.md), 1,764 of 1,800 normalized references never occur as a single interval. Only 33 exact answers are possible with the original guard. Preserve the denominator. Verify the quotation and its address separately from the language used to explain it. Greater resolution can refine the selection of an existing quotation. It cannot supply an absent reference word.

## Why judge retrieval, display and answering separately?

[The human selection split](evidence/CARAWAY-LOCATE.md) permits 304 complete short selections at 48 words, 283 with original cue closure, 251 with an extended set and 166 with all sentences. The direct 16-candidate list contains the evidence for 294 of the 305 short texts. Better retrieval can leave a reader with a source that does not fit. Retain the full denominators and separate the constraints.

## What does joint probability guarantee?

[Compatible pairs](evidence/CHERVIL.md) do not guarantee compatible marginal decisions. The default field issued 15 contradictory source and short-address combinations on 887 selection rows. The direct joint maximum avoided them and gave better exact long F1. Retain the joint maximum in the comparison. Change the training signal for the endpoints themselves.

## Charge the cost of retaining earlier words

An [independently optimized screen](evidence/FENNEL-SELECTION.md) showed 17 additional complete answers at 224 words. On 442 of 887 transitions it lost earlier words. Keep both that control and a truly nested version under the same guard. Measure correct answer selection separately from showing its words.

## Plan displays before filling the shortest one

The full [visibility comparison](evidence/FENNEL.md) still lost at all three scales. At 224 words [an exact oracle](evidence/ANISE-LIMITS.md) could not fix 171 of the 208 independent wins while keeping the earlier display. Test the order of decisions and the cost of a new excerpt with equal access for the direct alternatives. Preserve the [answer decision](evidence/CARAWAY.md) as a distinct objective.

## Give a direct reader the same freedom to plan

[ANISE](evidence/ANISE.md) showed that most of the largest screen’s shortfall could be avoided with the original probabilities. Optimizing in reverse order alone retained the entire largest screen. Include it, the independent choices, joint plans and their common guards in the next comparison. Judge an exact pointer separately from visible answer words.

## Attribute reader training to the reader

The [supplied-paragraph test](evidence/CUMIN.md) gained 432 answers and lost 26 with identical inputs. Use the specified last update for every follow-up. Give all direct controls the adapted reader, the same source shortlist and another chance to fit their own thresholds. Claim a field improvement only for an additional matched gain.

## Change where the reader looks

[The exact radius bound](evidence/SORREL-LIMITS.md) leaves little room for widening one early decision on the small screen. Model the distribution of answer locations over all retrieved passages. Use separate direct choices with identical measurements and a test of probability consistency.

## Measure the selected words after repairing probabilities

[A proof about score improvement](evidence/SORREL-ORDER.md) does not bound the human value of the top decision. Preserve the unrepaired scores and the simpler direct changes as serious baselines. Compare actual displayed words at each width.

## Keep resolution and storage claims separate

[The exact coarsening identity](evidence/TARRAGON-RESOLUTION.md) reduces the latent variables for solving. To restore every position requires the original within-group weights. Count these and any recomputation in storage or service claims. Increasing numerical precision does not establish a semantic improvement.

## What counts as a useful expansion?

Track the source independently of the visible short answer. The [trained reader](evidence/BORAGE-SELECTION.md) helped on its selection domain. The [frozen field](evidence/TARRAGON-SELECTION.md) transferred with [substantial answer errors](evidence/GINGER.md). On the [same 1,031 requests](evidence/TARRAGON-ENGLISH.md), 15 additional complete answers at the largest width coincided with 202 fewer complete passages than the previous planner. Keep both denominators. A gain in one cannot certify success in the other.

## Does increasing model size solve scope errors?

[The larger reader](evidence/DAISY.md) exposed two separate issues. It lost 805 previously correct answers during expansion and failed to reverse 785 of 1,107 answers when required with the whole passage supplied. Keep a test of paraphrases that require no change. Both kinds of error matter.

## What should change before another zoom comparison?

[The finite-menu bound](evidence/SAFFRON.md) is below the direct scores at every width, even with the key. [The unrestricted placement bound](evidence/BASIL.md) is above them. Change the placement space under the same coverage obligations. Evaluate context, exact answers and negation independently. Retain the improved [supervised reader](evidence/BORAGE.md), the [matched interval baselines](evidence/TARRAGON.md) and the [new compact controls](evidence/SUMAC.md). No objective has passed its full test.

## Improve which evidence comes first

[Tripling the number of proposals](evidence/PEPPER.md) from 256 to 768 added two net answers at 224 words and none at 48 or 112. Keep the proof of placement for a fixed order. Improve the ranking and include the same evidence in strong direct comparisons before building a bigger search.

## Give the next reader plausible alternatives

[The training panel](evidence/ALMOND-INPUTS.md) includes complete pages with many tempting negative passages. Compare the same initialization using independent and shared normalization. [Correcting for duplicate exposures](THEORY.md#975-exact-correction-for-repeated-exposure-of-a-source-address) is exact for repeated identical evidence. Test whether this helps even when repeats are scarce.

## Protect low-ranked evidence before claiming savings

[The half-read forecast](evidence/MANGO.md) chose its budget using only the cheap predictions. Gains over a count-matched mixture did not hold on the hardest cases against the full reference. The stronger two-read setting met the four quality means and lost its equal-count advantage. Include the older selective service and a wider range of source orders in the next comparison.

## The twofold requirement just tightened

[With every earlier ordering on the same queue](evidence/QUINCE.md), a feasible common mixture uses 1.5016 reads at the one-point floors. To halve this, use at most 1,537 purchases on 2,048 requests, keep the 27 low-locator cases and the 77 low-search cases in the quality tests, and beat the best fixed mixture at the same work. The previous two-read rule clears the mean quality constraints but loses on both costs and the equal-work comparison.

## Reconsider the next purchase after each reply

[In the same 1,536-call queue](evidence/PAPAYA.md) letting the reader spend up to eight on a difficult case hurt overall answers. Limiting each case to two calls still missed the floor by 0.77 points. The next design should reconsider after every call, including whether another question would benefit more. Use the same hard cases and the expanded 54,516 fixed entries.

[Rebuilding the queue](evidence/GUAVA.md) kept the cap of two ahead at the same work but removed a marginal first-queue lead for the cap of three. Rebuild future budgets within each paired draw, including the competing first and subsequent reads.

[Repricing every attempt](evidence/LYCHEE.md) preserved the equal-work gain. It left the one-point limit 0.54 points out of reach at 1,536 calls on the second queue. With 128 more calls the count ratio was 1.85. Fix the reliability of word decisions and first-queue hard cases before timing.

[The answer-key diagnostic](evidence/FIG.md) placed the first queue's hard-case ceiling at 62.13 F1 under the current same-address choices, below 66.20. Preserve the addresses and replies of every paid alternative when making the last decision.

[Training all versions together](evidence/MYRTLE.md) reduced missed flips but harmed stability. A change counts only if both responses are correct. Separate recognition of what changed from answering the original question.

[Testing every new return rule at fixed depth](evidence/MINT.md) brought the second queue’s tolerant price to 1.49970 calls. Even 1,536 calls on 2,048 requests miss 2×. Keep the 1,664-call choice as a potential timing comparison. Seek a change in which questions are purchased, monitor both hard groups and compare against keeping the old answer.

[Optimistic follow-ups](evidence/APRICOT.md) leave a tradeoff between scarce openings and low-ranked sources. Use the actual compact word alternatives to test whether unneeded calls can be spared before lowering the sensitive groups’ priority.

## Can we credit the group objective for handling negation?

No. [LAVENDER](evidence/LAVENDER.md) combines strong and weak readers and gains at all three widths against previous checkpoints. Adding the same observations to the ordinary competition erases that lead. Preserve individual and group controls with access to previous screens. Holding early verdicts can inflate persistence while losing recoveries.

## Should we rely on compact consensus?

[The exact bound](evidence/NECTARINE.md) measures sensitivity of F1 to changing a prediction. It cannot certify correctness. No allocation based on this evidence in the second queue met all requirements at 1,535 calls. Change the information used to make the answer or the local reader's ability to recover a missing fact.

## Can we restrict the reader to the four most probable locations?

[The four starts](evidence/HAZEL-FIRST.md) captured 99.72% of conditional mass but only 53 of the 83 starts with a literal reference. Measure the effect of replacing some confidence by evidence from other positions. Maintain direct scores and fixed readers at every resolution.

## Allow a quotation to continue in the stored book

[The fitting census](evidence/SYCAMORE-CHECK.md) shows that a supporting interval can be reached from a neighboring block even when the central block was never read. Keep these neighboring proposals available to direct readers as well. Train and grade their selection separately from the answer-key calculation.

## Keep all recognized sentences in the primary book reader

In the [four-book fitting check](evidence/SYCAMORE-PILOT.md), whole-sentence protection cost three feasible matches at 48 words. It prevented all measured broader cue omissions. Full-sentence and cue-guarded methods remain separately visible in the preregistered comparison.

## What failure can better excerpts fix?

[The exact observation bound](evidence/THISTLE.md) leaves 333 conflicts at 48 words. At 224 there are none. Even when a distinguishing sentence was already visible at 48, the grouped reader failed to update on 564 of 932 required scope changes. Use edit supervision on fitting passages to predict where the decisive sentence lies. Keep decisions independent at inference and measure the right change of answer as well as exposure.

## Does a gain in evidence imply better answers?

[The witness reader](evidence/CATNIP.md) reduced collisions from 333 to 271 groups, while a direct policy left 264. Retain the best direct choice, measure changed verdicts, and check stability on paraphrases. Fitting the joint reward alone was insufficient.

## Which training gain reaches all three screens?

[With competing locations](evidence/ALMOND.md), the fixed layout gained 80, 83 and 56 complete answers over the previous trained model. Stronger direct choices still led. Keep one-step inference and ordinary normalization, and test the connection between a chosen answer and the visible evidence needed to justify it. The gain on the 3,653 questions outside a prior short-answer panel was uncertain.

## Distinguish forecast accuracy, allocation and service time

[PANSY](evidence/PANSY.md) met the one-point means at half the fixed-mixture call count with an ordinary first-call ranking selected on the earlier queue. Keep that ranking as a strong alternative. A better estimate of current risk need not imply better acquisition. Reprice the fixed mixtures under article resampling, then charge every request and shared step before making a time claim.

## Reprice each comparison on the same resampled articles

[SUNDEW](evidence/SUNDEW.md) found the observed twofold ratio extremely sensitive to which articles appeared. Require simultaneous evidence for price, quality and equal-work advantage. For the selected 1,535-call ranking, the last condition held in all 10,000 resamples of the second queue. Only 80 met the other two together.

[Compute a tentative answer at one location](evidence/CHERRY.md) for the next implementation. Keep the two search models over all eight. Dropping every compact answer from the decision cuts more work but misses the quality floor. The observed one-candidate F1 lead at equal work does not establish a time saving.

[Preserve the minimum historical priority](evidence/AMARANTH.md) when batching necessary calls. Discarding it allows a later improvement to jump an already promised call. Verify the device result after regrouping before relying on the proof for recorded replies.

[Generate new answer locations and plan future screens](evidence/GINKGO.md). At the three widths, even an answer key choosing from the six proposal lists would identify only 2,399, 2,512 and 2,638 complete literal alternatives under the wider guard. Use distinct tests for naming the exact words and for showing them in context.

[Count physically distinct answer sets](evidence/MULBERRY.md). At 224 words the one-component ceiling of 2,809 is below the direct screen count even with the whole crop length. Extending to six components enables 2,935 correct answers with the key under a 30-piece cap. Train on completeness, test actual choice and keep both screen and naming scores.

[Use complete sets to measure the gap](evidence/LUPINE.md). Keep single-span controls. Do not rely on a count predictor to fix an answer ranked below another of the same size. [Within-size comparison](evidence/CHICORY.md) proves that 95 of 144 supportable list answers need different boundary scores or a change to their legal competitors.

## Keep endpoint eligibility separate from arithmetic

[LINDEN](evidence/LINDEN.md) missed its comparison against a masked reference by 2.06 F1 points. Even after excluding full computation on cost grounds, giving each skipped word to the nearest survivor slightly outscored the learned diffusion model. The best common-index method at half both arithmetic budgets still trailed the strongest full references by 2.11 points on the worse of answer and source. Keep every stronger comparison and test a different allocation of work.

## Separate locating an answer from exposing its words

The [OREGANO pilot](evidence/OREGANO-PILOT.md) supports testing distinct positions inside a multi-part answer. The structured and direct arms use identical weights at initialization and the same legal configurations. Score actual nested exposures independently of whether a named answer fits. The availability of a new equation alone cannot count as a scientific improvement.

## Separate missing evidence from unchanged verdicts

[JONQUIL](evidence/JONQUIL.md) showed extra differences in 121 groups while losing earlier differences in 63 groups at 48 words. The joint reader gained twelve correct groups from the first category and lost twelve from the second. Gains elsewhere were insufficient. The full passage still left 720 required scope changes unanswered. Measure whether the model's vote moved in the right direction before trying to sharpen it.

## Separate passage sensitivity from response preference

[The exact bound](evidence/EDELWEISS.md) leaves 443 unflipped pairs with the correct relative change, but a common preference cannot repair the 270 with reversed signs. Train the direction of change and test single-request calibration separately. Preserve the original numbers while testing [shape stability](EDELWEISS-DEVICE.md).

## Preserve history as a direct competitor

[The assignment loss](evidence/HIBISCUS.md) missed against shared inputs and 830 earlier options. Its relative response limit barely moved. Include the 261 new settings in further comparisons. Keep a direct control with access to the same earlier words and responses.

## Keep the novel comparison fixed despite the development deficit

[The selected rule](evidence/SYCAMORE-CHOICE.md) requires complete sentences. Include all 1,800 evaluation requests, all prior direct options and every new direct control. A sentence splitter alone does not prove semantic preservation.

## Separate missing classes from weak evidence

[The selected history reader](evidence/BALSAM.md) gave no unknown answers at the full view. Check the maximum possible gain from a shared preference before a more expensive intervention. Retain the costs of earlier inference and never assume the earlier decision was correct.

## Require additional evidence for withholding a verdict

[The feasible intervals](evidence/CALENDULA.md) show that restoring an unknown answer can erase correct binary answers. Try a question- and passage-dependent decision. The direct panel now contains the new 432 settings in addition to the prior 1,091 entries.

## What should replace an automatic override?

[Testing which answer to withhold](evidence/BEGONIA.md) reduced mean complete groups by 0.63 points [−1.02, −0.28] against its original policy. Keep all 2,259 tested policies as comparators. Prioritize a new source of evidence about what the passage entails. Two different retrospective controls improved the longer levels and neither beat the shortest level.

## What is the next scientific test?

[Change the reader during training](LOBELIA.md) where an actual difference is visible. Compare these marks to shifted positions and to independent training. [The paired controls](LOBELIA-GRADE.md) keep every previous competitor. [For complete lists](evidence/OREGANO-FIT.md), use the same fixed question to compare both fitted networks on the unmarked pages.

## What does an audit cost above the live delivery?

[PECAN](evidence/PECAN.md) proved and checked the exact union of requested visits over all draws. For 1,535 full calls on the second queue, charge the extra 191 as separate statistical work. Test batch sensitivity and never use the extra answers to revise the primary decisions.

## Can we trust the negation result after correcting the numerical schedule?

[Fixing the schedule](evidence/EDELWEISS-DEVICE.md) removed the discrepancies at repeated inputs. [The refit](evidence/HIBISCUS-CANONICAL.md) gained one group each at 112 and 224 words and the chosen policies stayed the same. Keep the negative conclusion. The current direct scores are higher still.

## What should the deployment test charge?

[The integrated pilot](evidence/CASHEW-PILOT.md) added 252.5 MB of contextual material to the search index. Retain the new writer and verify the actual paid responses in [the larger trial](CASHEW-CHECK.md). All pilot opening bids changed slightly against the earlier archive.

## Which competing reader has to be timed?

[The conditional two-call control](evidence/MACADAMIA.md) scores 86.77 F1 and 93.21 source accuracy on the second queue. Keep one-call controls on the equal-work envelope and give each constituent of the cheapest mixtures its own workload reductions.

## Separate refusal from a wrong list

[The trained reader](evidence/OREGANO-ANSWER.md) proposed only seven lists, fewer even than the eight correct lists from an earlier comparison. [Vary the cost of each extra part](JUTE.md) and test whether the right boundaries are available. Credit lost singles as failures too. Keep this apart from the nested display score.

## Separate useful decisions from robust savings

[Live purchases](evidence/CASHEW.md) confirm a benefit over the matched work mixture, including a positive effect of opening priority on the two hard groups relative to shuffling it. The paired interval against exhaustive reading still spans a large loss on the 27 late-locator cases. Keep hard-case protection and cost as joint requirements.

## Rank competing source locations

[The exact envelope](evidence/JUTE.md) excludes a count-only repair for the existing scores. Even the oracle single choice of count per question is insufficient. Let different windows compete at the answer level. Include controls with direct access to every proposal and the same measurement budget. [The small service pilot](evidence/MACADAMIA-PILOT.md) also supports rebuilding context for only the smaller set of requests when cheaper.

## Should the reader merge identical words from different places?

[Repeated wording](evidence/KAPOK-BANK.md) is a useful signal. On 902 questions every correct proposal shares its words with a proposal elsewhere. Retain the distinct addresses and compare a [proper loss for the predicted screen](KAPOK-RESPONSE.md) with direct predictions on the same features.

## Where is more resolution worthwhile?

[A coarsely sampled placement field](evidence/KAPOK-GRID.md) can miss hundreds of feasible correct answers. At step 16 refinement to every word yields at most 21, 9 and 3 more questions. Use the exact interval sweep to avoid missing narrow cases. Investigate how the scores choose between possible locations.

## Does scoring full-answer probability justify the extra work?

[The new display test](evidence/OREGANO-ZOOM.md) shows that the direct one-component score and the additive bound are highly competitive. Keep the 387 new matched controls and the 740 new direct choices. Separate visible evidence from a delivered answer and from the full supporting context.

## Where to spend computation on quotations

[KAPOK](evidence/KAPOK-PREDICTION.md) trained with all screen starts and lost to the best direct prediction at every width. At 48 words the best single direct choice realizes 1,356 of 2,245 possibilities in the proposal bank. An extra 430 are legal somewhere in the observed windows. [The solver pilot](evidence/MORINGA-PILOT.md) closed most of the gap between the best achieved and best possible predicted layout. Keep these questions separate when testing improvements to the predictions themselves.

## Keep source structure and cue protection separate

[NUTMEG](evidence/NUTMEG.md) found that 8,601,576 of 54,129,165 observed source positions were in intervals too long to show at 48 words under the wider guard. Recovering paragraph and row edges can preserve every original cue sentence. It can still omit a contrast in the wider guard. Report every relaxation alongside the original condition, including which cues disappear.

## Which service controls should carry forward?

Require the same independent reconstruction for every [fixed, earlier and adaptive service](evidence/MACADAMIA-FIXTURES.md). Preserve distinct repeated outputs and count both quality floors. Use a fresh collection per trial, and keep historical receipts outside the serving path.

## What would justify reusing layers of the answer model?

Use the first eight search hits as a ceiling on downstream source accuracy. [TAMARIND](TAMARIND-SEARCH.md) fits only on 192 training articles and includes the old search controls. The [summaries](evidence/TAMARIND-READ.md) cost 529,982,976 bytes in the research run, which records all five depths and questions. A live implementation must pay separately for all representations it retains.

## When does further optimization stop helping?

In [MORINGA](evidence/MORINGA-ZOOM.md), the tolerance-based replay halved the number of placement calls approximately while leaving the total number of complete visible answers across widths unchanged. The entire replay concerns layout. It cannot count as fewer expensive reads. Increase the reliability of the underlying nominations and check the width-specific evidence before attributing any gain to a finer solution.

## What needs to change in the reverse search?

The [new lexical and dense combination](evidence/TAMARIND.md) needs to retain 96.53% of reachable sources when subsequently choosing one on the 2,048 queue. Direct regressions are competitive on the same features. Retain the old trained prior and test direct reranking and later interaction separately. These are upper limits, with no speed credit.

## Can we keep the purchase order and just improve stopping?

[Even perfect stopping](evidence/BAOBAB.md) on the historical second queue would still fail on 9,563 of 10,000 resamples at one point. Move useful payments earlier, change the answer choices, or improve the initial offer. Keep the four quality measures and the old frontier. Smaller unmarked search alone will have little effect if the overall answer and hard-locator scores stay unchanged.

## Does crossing a table row solve the short-view problem?

Preserve the wide rule. [The conservative change](evidence/NUTMEG-ZOOM.md) helps literal containment in the familiar group, but opens three new ways to lose context. It can cut a protected sentence, omit an extended marker or separate a header from a cell. Remeasure exact views under the original guard before accepting any new gain.

## Should we invest in finer book search?

[Increasing recall beyond twenty passages](evidence/YARROW.md) can supply at most two points of additional exact evidence on the original release. Test first-hit ordering and the cost of fitting the words into protected views. Preserve the raw benchmark when using formatting diagnostics.

## Can changing the nesting algorithm solve the book task?

The [new decomposition](evidence/YARROW-VIEWS.md) isolates 306, 248 and 159 affordable hits unavailable to any selector restricted to the same menu. Even a perfect selector on the current proposals cannot retrieve them. Broaden the source evidence before tuning placement further. Forcing all sentences to remain intact changes the feasibility problem again.

## Why read the entire proposed passage?

The [new inputs](evidence/MIMOSA-INPUTS.md) remove the old restriction on where the reader can look inside the first five passages. The tradeoff is 11,688,316 active tokens on 3,000 requests before charging the existing rankers. Treat it as a quality test and reserve speed claims for a fully measured service.

## What does a higher score after editing tell us?

[The five development fits](evidence/LOBELIA-FIT.md) separate an ordinary reader, a group loss, a change in answer preference, and two localized interventions. The intervention did best on long views but fell behind direction training at 48. Keep the primary and the moved-location control unchanged.

## Leave the stronger retriever in the comparison

[Training against word search](evidence/TAMARIND-RESIDUAL.md) reached 9,009 correct paragraphs out of 9,498. Even the best observed correction after seeing the comparison answers found only 9,013, against 9,213 for the old prior. Isolate the information missing from one vector per passage before pursuing another change to this loss.

## Keep independent selection at each word limit

[The containment argument](THEORY.md#1027-when-should-nesting-improve-a-quotation) shows that the unrestricted independent optimum would already maximize expected utility for a correct common distribution at each width. Credit any gains specifically to observed improvements in the evidence supplied or in how it is used. Keep [both independent and nested readers](MIMOSA-VIEWS.md) in the comparison.

## Does correcting confidence alone change the best display?

[Scaling the probability of every nonempty span by the same positive factor](THEORY.md#1028-which-probability-changes-can-affect-a-quotation) preserves the exact maximizing display with zero reward for declining. [On development](evidence/MIMOSA-CHOICE.md), counting only the decision against the empty target would give a misleading impression of localization. Keep the full distribution and the registered display tests.

## Which new controls now lead on negation?

[Five objective functions for the same English reader](evidence/LOBELIA.md) produced new direct marks of 644, 729 and 732 complete groups at the three allowances. The primary localized objective missed all three and the 700-passage paired limits exclude zero. Add all five to the comparison. A supplied passage and different training from other systems preclude claims about book retrieval or general leadership.

## What limits the full interval experiment?

[The choice on 16 books](evidence/MIMOSA-VIEWS.md) shows that the solver reliably maximizes a quantity that overestimates literal coverage. Full integration tied a cheaper truncation in count, with both below the development envelope. Keep the primary decision fixed and test the distribution on the same 60 evaluation books.

## When can an omitted message be reconstructed?

[The estimate](THEORY.md#1029-how-much-can-interpolation-repair-in-one-round-of-attention) depends on distance, curvature and errors in the live rows. Free ends require a slope bound. Retain the fully paid prefix diagnostic and the masked numerical control in the [larger comparison](HORNBEAM-GRADE.md).

## Which comparison should an ordered response model face?

[The three-step identity](THEORY.md#1030-can-a-direct-reader-reproduce-the-order-of-three-observations) requires a direct model with unrestricted history products and one with the full interaction matrix. Both are included in [the calibration design](PALMETTO-FIT.md).

## Does the book reader need hundreds more candidates?

[The first 1,024](evidence/MIMOSA-FORECAST.md) already include 1,409 of the 1,423 targets reachable under current retrieval and marking. Concentrate on choosing among plausible spans and bringing more evidence into view. Preserve all 1,800 cases.

## Does signed area explain why a new ensemble beats the older readers?

[No](evidence/PALMETTO.md). Equally informed direct methods do at least as well and the per-width envelope leads at all three scales. Correct answers still become incorrect during expansion. Test genuine new observations at fixed evidence.

## Is the smaller reader limited by one missing message?

[Even exact skipped states](evidence/HORNBEAM.md) at the primary layer did not restore the answer quality of the existing sparse reader. Study what was removed across layers, including eligibility for the final answer. Preserve preparation costs.

## Does cheaper enumeration imply cheaper service?

[No](evidence/LANTANA-INPUTS.md). Even the short menu has a substantial cost. Separate new information about interactions from algebra on the same scores and keep the ordinary path as a comparator.

## Does a better forecast guarantee a better screen?

[No](evidence/ACACIA-INPUTS.md). A worst-case improvement in squared error over the menu can leave its ranking unchanged. Evaluate the final word addresses and semantic criteria separately.

## What does the two-order test settle?

[The rehearsal](evidence/MACADAMIA-REHEARSAL.md) verifies implementation and reproducibility on the pilot requests. GPU contention makes its times unsuitable for comparing service costs.

## Which estimate should be corrected?

[Keep the registered winner](evidence/ACACIA-FORECAST.md) for the placement test. Its lead over a single regression on development books is too small to justify a new complexity claim.

## What does the projection prove?

[All 480 development questions](evidence/ACACIA-DECISION.md) received a positive worst-case improvement in squared forecast error. The joint choice still lost six complete quotes at 48 words. Require an independent check of the selection objective.

## Is the bottleneck numerical resolution?

[Resolving 1,024 candidate spans](evidence/MIMOSA-BOOKS.md) recovered all but one count of the full model across the three budgets. Extra resolution has little effect after this point. Its service cost is unmeasured.

## How strict can protection be?

[Protecting every quotation](evidence/DOGWOOD.md) of one starting reader leaves only three additional hits across 1,440 development views. An independent starting reader could be protected with nested choices on just 116 of 480 questions.

## How much of the first draft must be reconsidered?

[A whole-book calculation](evidence/IRONWOOD.md) puts the minimum replacement allowance for a tie at six words [6, 20] for the primary development anchor. Even an oracle cannot beat the strongest direct counts at every level under a strict no-change rule for that anchor.

## Would another copy make room?

[An exhaustive source check](evidence/BANYAN.md) found no additional hit in the 16 development books from allowing the original quotations to move. Protect all earlier positions during expansion, while testing selective draft changes before committing to the initial view.

## What is the right control for contrastive attention?

[All 3,000 unmarked questions](evidence/HEATHER-INPUTS.md) can be presented after the prefix. Give every direct approach the same prefix reuse and access to both raw endpoints. Measure any extra benefit of the interior of the path separately.

Check [the full 2,048-request service](evidence/MACADAMIA-TIME.md) before interpreting the earlier result in calls. At equal reads the adaptive policy gained 3.82 points [2.95, 4.79]. Compared with the fastest fixed policy meeting all four one-point limits it saved time by a factor of 1.27. A different adaptive budget was still cheaper.

[Two versus four gates](evidence/CAPER.md) resolve the apparent discrepancy. A fixed reader qualifies in 15.17 seconds on answer and source. Adding the two difficult groups raises the fixed comparison to 20.72. In neither competition is a twofold service claim justified.

[Numerical pilot](evidence/HEATHER-PILOT.md) supports refining the interpolation from two attention observations. Preserve raw scores, the ordinary length-corrected contrast and the motion inside the field so they can be compared on the same passages. The interior peak test alone establishes no advantage in retrieval.

[Development selection](evidence/LANTANA-CHOICE.md) gives a direct control that uses all observed subsets without integrating a gradient. Preserve both that comparison and the cheaper approximation with the primary weights unchanged.

[Construct both extrema](evidence/HOLLY.md) with cells no longer than the longest legal quotation. Count the cost of constructing them and compare to evaluating the exact requested scores directly. Mathematical certainty about the reader’s decision does not guarantee its correctness.

[Retain the six-token opening](evidence/SYCAMORE.md) for both readers. The additional stop measurements cost 6,023 recorded seconds on the shared machine and gave −0.13 [−0.63, 0.39] points on average. Preserve the controls that won under identical input access.

[Use the full span law as a reference](evidence/MIMOSA-PAIRED.md) when testing whether a coarser one can certify the same decisions. Counting 38,238 extra solver calls for one more complete quotation motivates the question. A call count alone cannot show savings in service time.

[Keep actual writing costs in the next comparison](evidence/HOLLY-PATH.md). Ordered bounds saved individual queries, while canceling common material did nothing in a population with tied best paths on 12,126 of 12,139 examples.

[Test the cost of choosing the wrong display](evidence/ACACIA-BOOKS.md). Across 3,001 changed displays, 36 gained a quotation and 25 lost one. Better mean squared error can direct effort away from the alternatives that decide success.

## Before committing the opening

[Keeping all draft words](evidence/PROTECTION-BOOKS.md) prevented even a perfect selector from reaching the earlier best direct counts at the two shorter widths. This argues for testing the initial choice itself. For the [same forecast](evidence/HOLLY-BOOKS.md), moving from 224-word to two-word cells raised initial certifications from 16 to 1,765 of 1,800. Both paid grids were slower than a direct sweep returning the identical words. Improving an expensive representation needs a benefit beyond evaluating the original coefficients.

## Separate the book representation from the reader

[The comparative audit](evidence/LINEAGE.md) found lower cost and error using direct attention on the same fitted coefficients for all six recorded CPU comparisons. At equal directions, derivative training still improved another writer at both ordinary and doubled strength. Those outcomes motivate testing whether a better response changes a user's answer.

## Is 66.70% retrieval evidence for a generated solver?

The [score](evidence/GUTEN-AUDIT.md) describes finding a passage, averaging 363 words. The distance law can be [evaluated directly](evidence/GUTEN-CONTROLS-INPUTS.md) for all 4,323,000 regions with identical choices. A valid comparison without the signal needs new neural scores for each policy's own choices.

## Does the book result come from the ranking model?

[Matched displays](evidence/NOVEL-CONTROLS.md) give the 54.27% result a narrower interpretation. Directly ranking the same 512 proposals also passed the 33.25% single-window ceiling and reached 54.51%. Preserve the linked display and benchmark the reader independently. No generated book equation was required in either case.

## Does a more accurate attention memory imply better reading?

On [four complete titles](evidence/MATCHING.md), the strongest tested adaptations of two published selectors lost to the derivative writer. A direct writer at the same storage beat the derivative fit on ordinary questions. The mixed-regime gain supports a conditional training result. It cannot establish an advantage for generation or understanding.

## What did a high-resolution attention path cost?

[The existing capture](evidence/HEATHER-TRAIN.md) observed real questions and a neutral instruction. Its interior followed by analytic interpolation. It is worth distinguishing the stability of 5,759 out of 5,760 winners under rounding from whether any of them are semantically correct. Any large speed improvement here would have to address the source reads.

## Would more accurate title calibration resolve the failure?

[Even perfect additive calibration](evidence/TITLE-PAIR.md) falls short on the ordinary attention score, with 182 correct of 406 against 360 uncorrected for a hidden-state centroid. The proof applies to fixed per-title bonuses. Do not equate preservation of a response with preservation of the answers a reader needs.

## Should we develop a better router for the original passage reader?

[No choice among 184 rankings](evidence/RESPONSE-AUDIT.md) can rescue more than 14 of 406 requests at three. A simpler four-bit mean finds 231. Retire this scoring rule as the basis for semantic zoom. Retain the scientific question of whether an alternative operation can preserve the required distinctions.

## Should the reading application have its own goals?

[The original generator](evidence/HISTORY-TRACE.md) was absent from the ten highlighted application comparisons. Keep those results available as evidence about reading. Require a separate comparison that holds the record fixed and changes only the solver for any scientific claim about generation.

## Is the writing cost the whole problem?

[The earlier direct service](evidence/SERVICE-TRACE.md) took 264.91 s compared with 166.98 s for the queue. At unchanged throughput and quality, no number of fresh blocks after one write reaches 2×. The limiting ratio is 1.685×. Any new approach must reduce the price of delivery as well as setup.

## Should we count the lead over Qwen as a win for solving?

No. In a [fixed-reader substitution](evidence/PAPER-TRACE.md) a single update retained 7.02 of the 7.08 points. Keep the ability to quote exact text. Require a separate comparison of factual accuracy before claiming an advantage in meaning.

## Should we put more compute into larger grids?

No for this book score. [Exhausting the small grids and bounding all finer interpolants](evidence/GRID-LIMIT.md) gives at most 16 of 406 hits even with ideal choice of record and grid per question. That leaves representation and readout as the remaining scientific questions.

## Does the lead over the transferred model justify expanding?

No. The [published MuSiQue predictions](evidence/PAIR-RELEASE.md) reverse +8.71 points to −23.88. The 250 early decisions scored 249 versus 247, but the other 1,002 scored 503 versus 804. Benchmark the final reader separately. The local 13.02× speed ratio is a timing comparison against one running port.

## Should we rely on the current screen in other collections?

The [stronger final reader test](evidence/PAIR-FALLBACK.md) isolates real value in the stopping decisions. With the conservative rule, matching the published reader on average and on difficult HotpotQA cases costs 2.62 times fewer full decisions. A small-model pass above 12.01% of a full decision would erase the twofold case even before overhead. The same choice saves a factor of 1.16 on MuSiQue. Require a live cost comparison and transfer before using it as a general result.

## Retire the other original ranking as well

Even an oracle choosing a uniform resolution per question cannot improve on the generated field's [447 of 1,953](evidence/BOOK-ROOTS.md). Preserve its direct solver check for future use. The compressed input already supports 1,047 hits with ordinary cosine, so changing only the numerical approximation is the wrong intervention.

## Should we read every combination of visible sentences?

No. [Every subset](evidence/LANTANA.md) cost 43.01 times the ordinary grouped reader's tokens. The gradient tied the selected direct use of the same observations on average and lost to the strongest alternatives at every allowance. [The exact bound](LANTANA-LIMIT.md) shows that a common preference for a different answer class cannot recover the missing distinctions. Preserve the deletion test as a diagnostic.

## Did a smaller record cause the passage failure?

[Restoring all original attention coefficients](evidence/RESPONSE-FULL.md) left only four hits among 406 questions at four bits and ten with unrounded addresses. The hidden-state average reached 231 and 232. Retire this ranking. Require a test of the answer-relevant differences before spending more compute approximating another one.

## Should we keep the location score?

[Against removal](evidence/GUTEN-CONTROLS.md), it helped after neural reranking by +0.73 points. Against the 36-word Gaussian it tied, with 31 wins and 31 losses. Keep the signal available, give direct positioning equal status and do not credit the original AI generator.

**Keep the adaptive scheduler as an independent result.** A [one-update replacement](evidence/SWITCH.md) delivered +3.48 F1 over a fixed mixture against +3.71 for the equilibrium reader at the same 1,535 full calls. The equilibrium's paired edge over the stronger alternative included zero. All three versions failed strict quality. The experiment retains positions and operates on the second queue of training articles.

**Use complete groups in comparisons to published negation scores.** The [corrected test](evidence/CONDA-SPLITS.md) moves the 224-word gradient score from 37.77% on all 2,057 groups to 34.38% on the 1,402 with all versions. Its deficit against the strongest local method persists at every width, even giving the gradient reader perfect choice of three common answer offsets. The external study's 43.3% remains descriptive.

**Separate the schedule and the proposed words.** At the 1,535-call budget the [crossed comparison](evidence/SWITCH-PATHS.md) finds no measured advantage for equilibrium proposals against one update. Their contribution was −0.005 [−0.075, +0.029] F1. The schedule accounts for +0.237 [−0.093, +0.559]. The much larger advantage over shuffled assignments survives either compact reader.

**Changing only the spending limit cannot fix the adaptive result.** The [all-budget upper bound](evidence/SWITCH-LIMIT.md) allows a different schedule, compact proposal and spending limit per draw. At most 4,011 of 10,000 paired article draws could pass jointly at one point. The 583-call comparison uses answer labels on individual requests and has no deployment interpretation.

**Better choice among the same bought answers has a limit.** [The 27 late-locator cases](evidence/SWITCH-SUPPORT.md) account for most failures in a favorable upper bound. Even choosing among three policies' purchased spans with the labels can clear all four one-point quality floors in at most 6,614 draws out of 10,000. Extra passages for just those 27 raise the ceiling to 9,992. Identifying them early and pricing the additional observations remain open.

**Separate the decision to start from the decision to continue.** [The stage audit](evidence/SWITCH-ACCESS.md) found all 27 difficult questions got a check. Ten failed to reach the right source. Low confidence identifies more such questions than the opening bid among the first 191, but does not choose the right next passage.

**Retire the book log-mass rule as an answer decoder.** On [1,107 real answer reversals](evidence/SCOPE-PAIR.md) correctness on both versions never exceeded two for any single compact variant. Permitting an arbitrary constant preference per answer can give the 33-node reader at most 19 on the fixed derivative record. The scalar and the full vector answer different questions. A universal limit on all uses of the latter does not follow.

## Where the evidence is strongest

| Goal | What worked | What still fails |
|---|---|---|
| **Semantic zoom** | [Across 19 novels](evidence/SCROLL.md), at 4,096 words, linked excerpts recovered all required paragraphs on 54.27% of questions averaged by book. Even a single window chosen with the answer key could reach only 33.25%. | The linked view found all four sources on just 12.06% of the four-source cases. An important exception can be the last thing we find. |
| **Drastically cheaper repeated inference** | [Three runs of 10,000 questions](evidence/QUEUE-LIVE.md) took 166.98 seconds in total including indexing. At 84.90 F1 the queue passed four quality checks. It was 4.61× faster than reading eight passages every time. | The fastest qualifying competitor finished in 166.80 seconds. The target was 83.40. The queue **tied the competing reader** within repeat variation. |
| **Adaptive computation** | On [12,576 questions](TWOWIKI-FIT.md), the adaptive reader reviewed 23,770 of 152,883 sentences. Exact evidence was 88.64%, versus 87.27% for the [best mixture of static plans](results/twowiki_apr_effects.csv) at equal review volume. | A simpler estimate of error achieved 88.70%. The highest-accuracy primary reader achieved 88.98%, short of the 95% target. |

**The cost of protecting hard questions matters.** Across six familiar collections an [arrival-order reader](evidence/SENTRY.md) had 0.47% expected disagreement with exhaustive reading, but 5.85% on the questions where the winning passage came late. [A rule with an explicit guarantee for that group](evidence/SHIELD.md) reduced the latter to 0.23%. It used 7.84 of eight reads, up from 5.10. [Restarting early answers after further evidence](evidence/RESUME.md) recovered some of the saving on the larger collections, bringing the pooled cost to 7.52. On the four smaller ones it cost more.

**Can we reach four reads by improving the stopping rule?** [A lower bound](evidence/CURTAIN.md) says the first four collections require at least 5.97 on average when the last unchecked score can still win, the order is fixed and both limits must hold. Across all six, keeping the present earliest offers requires at least 5.44. The opportunity is to learn something verifiable about an unread passage more cheaply than scoring it.

**Can we learn which passages to read from the first paid answer?** On [30,000 prior questions](evidence/LANTERN.md), the first response helped cut work from 2.480 to 1.938 reads while improving F1 by 0.291 point. At a fixed price most of the benefit came from a single confidence bit. [Predicting the actual source](evidence/BEACON.md) and then updating with five score bands passed the four stricter pooled quality tests at 1.956 reads in a secondary comparison. A second batch still costs time. These results do not settle the twofold timing goal.

**Is it worth computing the field more precisely?** Increasing [the grid](evidence/PRISM.md) from eight to 128 intervals narrowed the forecast gap 117 times with little change to what people would read. A [continuous competition model](evidence/CHIME.md) with a new observation lowered the main method to 1.670 reads. A simpler source estimate passed the four stronger checks at 1.698. This is a secondary result, short of the one-read target. The actual responses did not follow the continuous model's proposed distribution.

**Will that advantage transfer?** The [same reading rule](evidence/CROSSING.md) used 1.87 passages on SQuAD, compared with at least 5.94 for the tested fixed choices at the same four quality limits, a **3.18× reduction in passage evaluations**. On AdversarialQA the ratio fell to **1.11×** and the uncertainty on both difficult groups exceeded the allowed loss. A perfect selector of the current nine answers could reach only 42.69 F1 there. A better answer from the correct paragraph is as important as the stopping decision.

**How robust is that comparison?** We [gave the fixed reader all 1,908 settings](evidence/YARDSTICK.md), including the new word-based rankings. The best fixed mixture at the four sample quality limits now needs 3.811 reads on the original 30,000 questions. An [adaptive lexical reader](evidence/OVERTAKE.md) reached **1.392**. Its 2.74× advantage in paid reads came with a gain of **1.521 F1 points** at equal work. This is a secondary result. The primary field reader needed 1.638 and gained 0.886. At equal work, neither retained a clear advantage on SQuAD development and both lost on AdversarialQA. The earlier 3.18× comparison on development depended on a smaller set of competitors. This is why the timing goal uses the strongest qualifying alternative.

## What should change first?

1. **Science.** Predict whether another passage will complete or contradict an answer. Test against human references. Agreement with a full reader can preserve its errors.
2. **Architecture.** Retain exact source coordinates, show linked evidence together and explicitly represent what is missing. Give the reader an option to spend more on that gap.
3. **Engineering.** Count index writes, new questions, first answers and subsequent zoom changes separately. Use the simplest policy that preserves quality on difficult cases.

**Recommendation.** Continue with a verifiable reader for actual books and collections. Make the next release contingent on finding the missing evidence and preserving difficult answers at lower total cost. A visually convincing field alone would not meet either test.

## Questions behind the decision

[A memory for new questions](#a-memory-for-new-questions) · [When extra evidence changes the answer](#when-extra-evidence-changes-the-answer) · [Finding several sources](#finding-several-sources) · [The cost of a new request](#the-cost-of-a-new-request) · [Quotations and second opinions](#quotations-and-second-opinions) · [Resolution and missing information](#resolution-and-missing-information) · [Searching a whole book](#searching-a-whole-book) · [What slows the reader down](#what-slows-the-reader-down) · [Which comparisons can we skip](#which-comparisons-can-we-skip) · [Further limits and smaller models](#further-limits-and-smaller-models)

**When can we safely reuse a prefix?** Preserving the short last block [restored every recorded value](evidence/STABLE-RISK.md) on 39 selected sessions where ordinary reuse changed ten answers. Both processed 89,934 prompt positions and took about the same time. The protection worked on this device. The boundary at ten rows can change with the implementation.

**Numerical correction.** An [audit of cached language-model requests](evidence/TRIANGLE.md) found a GPU mask discrepancy. It changed 129 of 253 flagged outputs among 23,691 earlier generation calls. The main 9,830 passage-expansion calls and 7,424 all-subset calls have no such exposure. We corrected all readers in the new whole-story experiment before evaluating complete stories.

**Does a longer view help?** On [228 questions about 19 novels](evidence/TURN-REVISED.md), expansion from 256 to 1,536 words under a concise instruction raised F1 from 27.00 to 30.52. The corrected gain of 3.518 points now clears the adjusted threshold [0.029, 7.145]. The gain was larger where the last missing passage entered view. Fifty-nine replies still got worse, and the independent meaning check fell short.

### A memory for new questions

**Can we learn when to trust the early letter?** [Combining seven predictions](evidence/COUNCIL.md) preserved 1,549 answers with 22.7% less arithmetic. The best human score came from a fixed stop at layer 28, beating the full reader 1,093 to 1,062. That choice was identified on this evaluation. No method halving work came close on quality.

**Why not just improve the rule?** [With the current predictor](evidence/CREST.md), even someone with all the final answers could save at most a factor of 1.870 in arithmetic while changing only 15 choices, after dropping the exit cap. With seven predictors the optimistic limit rises to 2.113×. The reader would have to know which early answer is correct.

**Can a fitted field replace the actual story cache?** The [first all-layer pilot](evidence/FOLIO.md) compressed the average reusable memory from 1,031 MB to 32 MB. On 66 questions it got 29 right, against 44 for the full cache. Raising the budget to 61 MB recovered 36 correct answers. Storing all positions at four bits used 290 MB and retained all 66 choices in this pilot. The cost of writing the memory consumed much of the saving.

**How close are we on time and quality together?** In a [43-reader comparison](evidence/MATCH.md) on those four training stories, one pass produced a 34 MB memory and 39 correct answers. Ready reading took 28.24 seconds against 40.75 for the full cache. Including setup that became 163.69 versus 159.59. The most accurate reader exceeding twice the ready speed scored 34. Even the full model missed 22 answers.

**What does finer integration preserve?** In a [controlled numerical example](evidence/BARY.md) a finer solution lost a property that mattered to the memory. A single step preserved the total attention and weighted content. We found a way to retain those totals at every step. Fitting for longer still increased error on new random queries.

**Can we write a better memory before seeing the questions?** In a [GPU test of the first layer](evidence/ORBIT.md), moving a story's internal queries to likely future positions lowered output error from 24.51% to 8.04%. Changing both sides of each dot product removed a separate weight mask at 0.27% additional error. This rerun supersedes the [earlier CPU calculation](evidence/ANGLES.md), which lost positional precision. All 66 questions used four training stories. The test stops before grading any answer.

**Can a single fit cover all future attention splits?** We [proved a formula](evidence/SEAM.md) for a continuum of mixtures. It needed only one regression row per probe. That [improved the assumed average loss](evidence/SEAM-FIRST.md) while raising actual output error from 8.00% to 8.25%. A better estimate of what the reader will ask still matters.

**Can we halve the work just by shrinking attention memory?** [Counting the dense operations](evidence/PREFIX.md) on 1,552 questions shows that keeping 216 out of about 6,575 positions can reduce that work by at most 1.505× against an already cached story. Halving it would also require doing less work on the new words. For example, a uniform early exit would have to finish by layer 27 of 36. Memory traffic may change the elapsed time substantially.

**Can we predict when the model has seen enough?** At layer 28 of 36, a [forecast from consecutive observations](evidence/VELOCITY.md) agreed with the final model 980 times in 1,006 calibration questions. A fit using just the current state also achieved 980. Both missed more than the 1% target. Selectively accepting only some answers could still save work.

### When extra evidence changes the answer

**Does solving an equation improve an answer?** In a [paired experiment](evidence/FEATHER.md), learning to solve a field over the words raised answer F1 from 66.22 to 67.13 with the same paragraph already chosen. It did not improve every collection. [Using one new quotation to decide when to read fully](evidence/DIVIDEND.md) brought the mean to 1.042 full reads versus the fixed minimum of 2.270 on the original questions. Against the previous adaptive result, it must issue the added proposals for less than **5.13% of a full read each** to save time at equal overhead.

**Can the question become part of the equation?** [A reader with question and passage words in one equation](evidence/JUNCTION.md) gained 1.08 points over the previous path reader at fixed paragraph. It performed best with one exchange. A model trained for joint equilibrium lost 0.38 points to it. Solving an equation more precisely can tell us when its answer is stable, while the better trained answer can come from an earlier stopping point.

**How often does the reader have to wait?** On [five queues with 43,570 questions](evidence/RELEASE.md), buying the next two fifths of the remaining budget each round reduced waits from 249 to 87 with identical purchases. The final check also caught a more aggressive version changing 74 answer choices. Inference still needs most of the same model work.

**Is the uncertainty useful?** [A reader that counts alternative word spans](evidence/CONDUIT.md) passed the four pooled quality checks at exactly one full read per question on average, plus a small proposal. Fixed methods needed 2.22 times the full reads for the sample targets. At one read, the new reader gained 0.836 F1 points [0.595, 1.074] over the best fixed mixture. The main effect was choosing which questions to keep reading. The pooled result has a narrow margin, fails on the individual panels and reverses against fixed reading on adversarial questions.

**Can we guarantee the budget?** [A shared queue](evidence/CAPACITY.md) enforces one full call on average, with an extra small proposal per question. A fixed mixture needed 2.22 times as many full calls to meet the four observed targets on 30,000 questions. Changing the mix of articles changes who gets the final calls. Reallocating them each time missed the overall F1 lower limit by 0.064 points. The policy also lost to fixed reading on adversarial questions. A quality guarantee remains open.

**Can we get below one full read?** [The revised opening and final choice](evidence/ACCORD.md) took 0.938 full reads per question, beating even the upper work check. It won by 1.49 F1 points over fixed mixtures at equal work on the original questions. Two quality checks against full reading failed. On the 480 difficult questions it had the correct passage in hand 326 times but kept it just 258 times. A different final vote at identical work kept it 295 times while lowering overall accuracy.

**Can we skip most of the drawing?** For [one word-location field](evidence/GUTEN-FIELD.md), proof and experiment agree. Peaks can occur at a matching word or an edge of the region. Sampling there took 3.04% of a full grid and gave the same result in every region. The scan ran 21.10× as fast, or 1.30× including the book and request setup. This compares two solutions of the same equation. It leaves the accuracy of the recovered passage to a separate test.

**Does a flow help when two passages matter together?** [Twenty-three held-out stories](evidence/FABLE.md) gave 75.55% average complete recovery against 75.37% with direct optimization. The difference is inconclusive. The field chose all three displays 48.34× faster than exhaustive search on the same scores. It still missed necessary evidence on 39 of 87 multi-section questions at the widest view, even though 86 could have fit. Test the proposal of locations before expanding the display budget.

**Does the one-read advantage travel?** [Four new collections](evidence/SQUADSHIFTS.md) say no. Quality held on Wikipedia and news, where some fixed mixtures were already cheaper. The reader missed two difficult groups on Reddit and reviews. Overall it got 61.83 answer F1 against 62.06 for the best fixed choice at the same allowance. In 7,990 of 36,419 requests the right paragraph was outside the eight available. In another 3,388 it was available but passed over.

**Can parallel solution preserve the reader’s choices?** [All 3,072 proposals](evidence/FAST-QUOTE.md#can-the-equation-itself-be-evaluated-faster) retained their exact coordinates in a comparison of the faster GPU solver and the previous implementation. It took 0.492 seconds versus 0.651 for the same network with a CPU solve, and 4.250 for the earlier CPU program. That improvement alone cannot guarantee a faster answer.

**When did a lower resolution finally halve time?** On [949 descriptions of known books](evidence/GLINT.md), the first pass skipped common words and the final one restored everything if needed. The reader reached 94.12% with 41.12% of the words, taking 28.25 ms versus 61.01 ms for full order. This meets the three local targets with the service ready. It still gives only 1.15× against the fastest other qualifying method.

**What did we learn from compiling the entire reader?** [Both readers became faster](evidence/GLIDE-FAST.md). The adaptive order model took 33.55 ms versus 60.15 ms for the full model, still short of 2×. The earlier word index took just 18.28 ms and found 833 chapters versus 856 for the adaptive reader. How much to pay for each of those extra correct locations is a practical question.

**When can we stop reading the description?** [A different threshold at each stage](evidence/GLIDE.md) saved 64.25% of the words at 94.70% book-weighted accuracy. It met the agreed quality limits and outscored fixed schedules at equal word cost by 5.48 points. It was 1.69× faster than full reading. Full reading still found five more individual chapters.

**What information made a short description useful?** [Knowing where the words occur](evidence/GLIMPSE.md) accounts for much of the gain from 53.35% to 68.05% chapter identification with 24 words. Reading in order further helped on longer descriptions. The exact update ran 7.89× faster than enumerating all pairs. The new service stopped on 559 requests before the end. In 21 of 25 losses, the reader had actually seen the entire description but used a partial model.

**Does verifying an address have to cost much more?** [Six initial directions](evidence/CONE.md) gave all 949 numerical answers in 1.14 ms, 16.61× faster than the previous verified reader. A faster unchecked method missed two. The equation located the intended chapter just 379 times. A simple word index got 822. Spend the next effort on the query and the representation.

**When does finer resolution help?** On [949 descriptions of scenes](evidence/BEND.md), the same chapter won at both ends of the attention range on 75 requests with a different chapter winning inside it. The adaptive reader could establish the best chapter over 99.918% of the range. At equal resolution it spent 0.105 seconds versus 1.359 for uniform subdivision at four splits. A matrix approximation for a single point was much faster and missed just two winners. Use the interval method when the question concerns a change between points.

**How much does accurate reconstruction buy?** The [first adjustable chapter record](evidence/ORIENT.md) matched every winning address in 949 comparisons. At the requested attention settings the full calculation identified only 45.18% of chapters. Fixing the setting at the trained value achieved 54.04% and was much faster. Leave that setting available even when a reader wants to explore.

**Which chapter writer should we use?** Start with [the direct prediction of a reader's account](evidence/VOICE.md). It gained 7.13 identification points over the earlier specialist and gave up 0.16 points of ordered overlap. A follow-up calculation puts both lower limits over their thresholds. The main method that made chapters compete scored 8.28 identification points lower than this direct method. The average 256-word display had nearly 18 separate excerpts. A recognizable chapter can still be difficult to read.

**Can we tell when an additional paragraph helps?** A [model of the effect of an addition](evidence/DISTINCTION.md) improved ordered overlap by 0.32 points across the three widths. At 64 words it raised chapter identification by 4.85 points over the earlier specialist. At 256 it lost 5.58. A rule allowed to discard earlier evidence gained 1.90 points on average over the new nested writer. The cost of preserving an early choice is measurable.

**Can a view keep the central account too?** [Protecting half the earlier specialist’s words](evidence/EMPHASIS.md) kept ordered overlap within 0.09 points of that specialist. Identification rose by 2.49 points. We had asked for four. Fifty of 467 chapters became harder to identify at 256 words than at 64 even when every earlier excerpt remained visible.

**Can we make a short view distinctive?** Across [467 chapters](evidence/PORTRAIT.md) the main writer scored 47.29% on matching outside descriptions, 0.70 points above the best earlier rule with a wide interval. Allowing repeated clues partial credit scored **51.55%**. The earlier specialist still scored higher at 256 words and on ordered word overlap. A view can be useful for recognizing a chapter while leaving out much of its story.

**Can we trust an answer to improve as we zoom?** [All 16 views](output/Vectorai-Passages.html) on 464 questions showed that adding a marked source sometimes lowered F1 on **408** of them. At a 60% token budget, deciding from a [learned gradient](evidence/CUBE.md) scored 26.84, direct prediction scored 28.30 and the unrestricted full view scored 30.16. A finer numerical grid cannot repair a predicted change with the wrong sign.

**Can we protect the answer itself?** [Without knowing the reference](evidence/DAMAGE.md), we can guarantee that word-overlap F1 will never fall. In practice this almost always keeps the first nonempty answer. On 1,366 searches the guarantee scored 30.65 versus 30.66 for the latest answer. On 464 questions given all four true passages in stages, it scored 18.42 versus 30.16. [Stopping after the first real answer](evidence/PAUSE.md) used 2.40 recorded model seconds per search question, the same as a simple rule. A word-overlap guarantee can miss reversed roles.

**Can we let the answer change selectively?** [Leaving out one book at a time](evidence/JURY.md), a model choosing among the replies already generated lifted search F1 from 30.66 to 33.45. The number of questions with a decline at any stage fell from 643 to 248. With marked passages F1 rose from 30.16 to 31.10. A simpler direct model scored 33.72 and 30.48. The result supports choosing among answers. The extra benefit of predicting differences and correcting them is unclear. Every method paid for all the calls.

**Which answers are worth buying?** [Replaying the decisions in order](evidence/SURPLUS.md) cut search generation time from 14.48 to 5.54 seconds at 32.86 versus 33.72 F1. At equal time the improvement over the best fixed mix was 0.65 points [0.14, 1.37]. With true passages already located, a single wide answer scored higher in less time. These costs exclude retrieval and routing.

### Finding several sources

**Where did a larger field help?** On [480 four-source questions](evidence/RECIPROCAL.md), expanding the search across the book let us find all four sources in 390 cases at 512 candidates, up from 269. A [simple addition using the same links](evidence/BREADTH.md) reached 394. At 32 locations the field found only 44. Finding the missing evidence and choosing the best few passages remain separate problems.

**Can we send fewer passages to the next reader?** A [shared list](evidence/EXTENT.md) reached the old 512-place evidence targets at 247 candidates on average. A simpler adaptive reader did it at 240. The best common fixed mixture needed 265.91. Harder questions got more places, but the one-source group lost nine successes at 247 compared with the old 512. All methods still have to pay for their predictions.

**Can we double the gain just by choosing smarter reviews?** For [three decisions on 1,953 requests](evidence/CARRY.md), allowing slightly larger views preserved every selected passage with 25.53% of the full review tokens. A simple rule already used 26.99%. A separate [check of 124,992 schedules](evidence/TARIFF.md) limits any further improvement over that rule to **1.127×** across all word prices under the same retention and stopping conditions. Finding better evidence and sharing work across requests matter more here.

### The cost of a new request

**How often should we check a short answer?** [A differential equation](evidence/SENTRY.md) gives the future cost of catching an error today. Checking a random fraction of offers can protect the whole stream even if its subject changes. On six collections the reader needed 5.10 of eight checks on average. Expected disagreement with the exhaustive reader was 0.47% overall but 5.85% when the winning passage came after the first four inspections.

**When does reuse pay?** For [25 known kinds of question](evidence/DENSITY.md), storing compact replies beat re-reading the sentence at two different questions per source and was 2.67× faster at three. Across all 245,300 distinct requests, the compact reader took 1.95 seconds versus 34.28 to recompute and 1.70 to store and serve the full replies. All agreed. Only the original 10,000 have independent answer labels.

**When is the field precise enough?** On [10,901 forum searches](evidence/HARMONIC.md), an adaptive calculation took 0.337 seconds versus 0.784 to solve all prices exactly. A separate 7.7-second integer check proved the same passages would be bought in all 223 batches. The proof covers the purchase rule. A much cheaper probability rule still matched retrieval quality.

**Does zoom improve the answer?** We made [9,830 fresh model calls](evidence/FINISH.md) on 1,366 reserved questions. When expanding an intact display recovered the final missing paragraph, answer F1 rose by 5.73 points on average. When all evidence was already available, it fell by 3.60. Predicting the last missing source increased complete support from 33.62% to **35.58%** at equal average input cost. The answer gain was inconclusive.

A 256-word field scored 31.58 F1, versus 31.60 without the nonlinear terms and 31.55 after certifying an optimal solution. It beat the released LEAN sentence filter's 25.14 here. It took about a quarter of the long view's ready time, while intact support fell from 43.41% to 26.65%.

These are separate experiments. The hardest comparison is with a well-tuned alternative given the same inputs. We cannot claim a general state-of-the-art win.

### Quotations and second opinions

**Can we share work between repeated mentions?** [Computing the chance that an answer appears at least once](evidence/RELAY.md) took 0.285 instead of 4.102 seconds for all 98,432 names in a repeated 512-word passage. When a large model's forecast is already known, deciding its three views on 1,959 validation questions took 0.50 instead of 7.84 seconds. Every displayed address agreed. The time saved depends on what the rest of the system needs.

**Do earlier quotations survive a closer look?** On [1,959 validation questions](evidence/TALLY.md), the new reader reached 71.45 exact F1, up from 67.21. With the new weights held fixed, estimating counts as well as positions improved F1 by 1.42 points [0.50, 2.40]. Two expansions added 349 names without moving any earlier answer. Only 133 additions were correct. The released specialist still led 74.90 to 70.20 on questions with several answers.

**Can we read less by deciding when to stop?** [Adapting depth](evidence/RUNGS.md) reached 61.05 F1 at half the token-layer work, versus 53.39 for the best fixed mixture and 71.45 at full depth. A simpler policy choosing the largest immediate gains tied. At three quarters of the work we reached 70.70. These are replayed computation counts.

**What if the small reader finishes first?** [Letting it request a second opinion](evidence/GRAFT.md) on 594 of 1,959 questions lifted half-budget F1 to 70.23. This beat the best fixed mix by 1.58 points [0.35, 2.66]. A simpler adaptive rule reached 70.49. The gap to the full 71.45 remains too large to certify a loss of at most one point. These comparisons count multiply-adds.

**Did that save half the time?** [Before the optimization](evidence/CLERK.md), the fastest reader within one point on 1,959 questions led the closest eligible competitor by 1.23×. [Giving the improved calculation to all 18 policies](evidence/RELAY.md#what-happened-when-we-ran-the-full-service) reduced the lead to **1.18×**. It took 20.45 seconds versus 24.09. The full model took 28.69. Even the first pass and ranking alone took more than the 12.05-second target. The quality interval still allows a loss of 2.84 points. A [small model taught to protect unlikely answers](evidence/PUPIL.md) reproduced the larger reader's choices more often, yet ordinary F1 was still 4.23 points lower.

**Can we tell who needs a specialist?** [We chose 392 questions](evidence/REFERRAL.md). Most were list questions as intended, but the specialist improved the selected lists by only 1.20 points. On the skipped lists the advantage was 24.18. The primary policy added 0.44 points overall. The interval included zero, and this specialist may have seen the validation questions.

### Resolution and missing information

**Is more resolution always useful?** In [100 searches](evidence/FANS.md) every compact score could increase and yet an eventual winner temporarily disappeared in 58. [Calculated gradients](evidence/PROBES.md) show how the choice of direction can hide two interactions forever, however finely we sample one line. For a [million scores](evidence/SHORE.md), where we placed 99 samples mattered more than using a larger uniform allocation.

**Can we handle extremely large fields?** [One million synthetic positions](evidence/CENSUS.md) imply 500,000,500,000 source intervals. A [new search](evidence/CROWN.md) handled all nine families at that size given a forecast of the number of answers. It matched 44,072 display decisions on real questions. This test begins with scores already supplied. A new forecast can require more work. The memory can still exceed the original endpoint scores.

**Can we detect when information is missing?** [With unfamiliar relationships](evidence/ABSENCE.md), our answer model reached 66.06 F1, above the [published 58.9](https://aclanthology.org/2023.eacl-main.224.pdf#page=7). A simpler model on the identical inputs tied it at 66.05. A reusable article model fell to 38.50. At half the token-layer work, [adaptive depth](evidence/EXITS.md) beat the best fixed mixture by 6.25 points and still fell 6.45 below the full model. The gap between a reusable memory and reading the source with the question is the pressing scientific problem.

**Can we answer a different question with the same evidence?** Across [11,277 edited requests](evidence/INTENT.md) outside our diagnostic sample, the new reader reached 90.40% exact on a fresh read and 92.58% when it could reuse a compatible earlier quotation. A simpler model with the same privileges reached 92.34%. In the original task the [complete linked answer](evidence/PREDICATES.md) matched the answer, all supporting sentences and claims together 83.65% of the time. This is a specialized 34-relation setting. The major gain came from identifying what fact a user is asking for.

**Did the mathematics improve what the book remembers?** On [four novels](evidence/RAYS.md), learning attention responses and their rates of change reduced error in the difference between books from 13.02% to 10.70% at ordinary strength. Doubling query strength reversed the advantage. Choosing a book by attention mass failed even with the original keys.

### Searching a whole book

**Can we retrieve evidence after discarding the original book vectors?** Across [16 editions of 15 works](evidence/SHELVES.md), a 41.54 MB memory replaced 4.40 GB of source vectors. The compact and original readers found all evidence in eight passages on 452 and 451 of 1,547 questions. Fourteen gained a complete answer and thirteen lost it. With the two editions of the same work grouped, the adjusted interval still allows a loss of 1.06 points. A trained reranker found 547 complete sets. The [adaptive calculation](evidence/WATER.md) reproduced every top eight for the compact score while fully evaluating 0.69% of candidates in the contextual search. Exact quotation still needs the source.

**What happened with a stronger starting model?** On [1,953 questions across 19 works](evidence/VERTICES.md), the twelve-byte memory was 14.66× smaller than the half-precision document vectors. It kept 81.39% of the first eight passages and found all required evidence on 615 questions, compared with 626 for the original model and 710 for a trained reranker. The [stopping experiment](evidence/LAST.md) showed why better ordering matters. At 32 passages, even knowing the winners ahead of time could save at most 1.97× at the measured success if we always have to read through the last winner.

### What slows the reader down

**Can we get twice the speed on new questions?** A [14-way comparison](evidence/COURIER.md) on 30,000 questions put the short opening at 245.63 seconds. That is 3.32× as fast as eight full reads but only **1.08×** as fast as the cheapest alternative meeting all four targets. The short reader lost 1.07 F1 points overall and 3.68 on 480 difficult questions. The earlier rule using 265.11 seconds remains the better choice on this workload.

**Could a faster shared step change that decision?** For [47 recorded choices](evidence/UNION.md), a calculation that gives the router every answer in advance limits its advantage to **1.776×** at any common acceleration of the reading step. This applies to routing whole blocks, even with free switching. To go further, change what happens inside a block or what gets stored for a new question.

**How much more does the reader need to know?** A [calculation on five fixed actions](evidence/CHANNEL.md) found the least work if the reader sees the locator's returned rank and quotation length class. It needs 7.29 full reads on average. If it sees every outcome first, 0.33 reads suffice. Under an allowance of one read, a useful signal must carry at least 0.1148 additional bits per request. A larger signal can still be useless if it misses the cases that need more evidence.

**Would a single bit be enough?** Even a sender that knows every answer needs the reader to spend [0.938 reads with a binary message](evidence/SIGNAL.md) on the same questions. A third symbol reduces that to 0.372. At one read on average, two symbols fail if randomly flipped 0.9% of the time. This suggests testing at least three choices for how far to read.

**Can we train a reader to see beyond its short window?** On [3,072 design questions](evidence/OUTSIDE.md) and four 48-token windows, a learned field for missing context scored 80.60 F1 versus 79.04 for the original reader and 80.44 for averaging. In [2,556 ways of asking for longer inspections](evidence/RECHECK.md), none met all four accuracy targets. In one 256-unit configuration, even a perfect final choice would repair just four of 156 differences from the full model. We have to buy the missing evidence earlier.

**What prevents a twofold gain on new questions?** In [78,120 live retrievals](evidence/LAST.md#what-happened-on-actual-requests), the fastest direct alternative within one point of the original on both quality measures took 9.64 ms per question. The common query encoder took about 8.7 ms. Even perfect search would miss the 4.82 ms target at that cost.

**What if we replace both encoders?** A [new trial of 175,770 requests](evidence/RAPID.md) reached **3.09 ms**, down from 9.86 for the original shortlist. The smaller model completed 623 questions to the original's 618, yet the uncertainty across works still permits a loss greater than one point. A simpler static competitor completed 620 at 2.76 ms. The strongest trained original reader in this trial completed 663. These are source retrievals. Generating an answer is a further expense.

### Which comparisons can we skip

**Can we compare a few candidates with the entire novel?** A [formula for the book-wide score distribution](evidence/SPECTRUM.md) reproduced every top eight over 1,953 requests at 0.500 ms per query, compared with 5.192 ms to compute the same comparison by scanning. A simpler sparse scorer took 0.248 ms and completed 634 versus 646. Including setup, the two costs were 15.42 and 27.03 seconds. The formula accelerates one operation. Choosing a different scorer can save more.

**What if we inspect only the passages likely to change a decision?** The [joint three- and eight-passage reader](evidence/RIVER.md) checked 5.17 of 512 candidates on average. It completed 658 questions in 2.98 ms per request against 659 in 7.58 ms for a full local comparison. A simpler positional rule matched the 658 at 2.03 ms. The best quality on this trial came from a stronger original reader with 691 successes in 16.86 ms. It completed only three of 509 requests for four pieces of evidence.

**Can we open just part of each passage?** [Buying individual matches](evidence/NEIGHBORS.md) recovered all three lists in order 97.08% of the time. At eight a matched whole-passage strategy used 7.62 times as many detailed comparisons. A simpler partial reader used 1.26 times as many at the fitted settings. The live rule still took 11.00 ms per request versus 10.06 ms to read all 58 candidates. Neither approach assembled even one complete set in the four-source task at eight.

**Can we repair an arithmetic loss?** [Adding six constants](evidence/GAUGE.md) left every mathematical ranking unchanged but raised actual complete sets in one packed reader from 464 to 626. The direct computation also reached 626. [On a second model](evidence/ARGUMENT.md), the repaired search returned 7,027 of 7,030 requested addresses. Its adaptive version still lost 13 marked answers on balance.

**How far should a question look?** [Buying the most useful reviews](evidence/SCATTER.md) recovered 741 of the 742 complete sets found by the same scorer after inspecting every candidate, at 17.18% of its token bill. A simpler rule made the same 741 questions complete. A better interpretation of the replies mattered more than the precision of the decision field.

### Further limits and smaller models

**How far did we push resolution?** On [1,048,576 generated candidates](evidence/STRIPS.md), even 160 ordinary samples missed nearly the entire gain in a symmetric test. We recovered over 99.9999% with 149 concentrated near the ends. On the first question of 20 actual editions, just five ordinary samples already chose every one of the 772 reference purchases.

**Can the model connect different clues?** A [new law for different parts of a question](evidence/ROLES.md) made the correct evidence combinations more probable. [Passing scores through related passages](evidence/INFLUENCE.md) still failed to beat the simpler local correction.

**Can we learn from earlier questions?** [A reader with memory](evidence/SUBJECTS.md) completed 745 requests, tying a running average and trailing 751 for the original reader. Even knowing the subject and the best budget split could recover at most 32 of 250 feasible four-source answers if the order within each group stayed fixed. The next reader must distinguish passages about the same subject.

**Can we shrink the models?** [Two smaller encoders](evidence/TWINS.md) used 13.99 MB of shared files versus 134.32 MB, while complete evidence dropped from 626 to 596 cases. In the separate [six-layer quotation test](evidence/HALF.md), teaching from the full model helped but left a gap of 7.80 F1 points. Storage, work and accuracy must all be measured independently.
