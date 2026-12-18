# Can one book support many levels of reading?

**Vectorai · Third study · 18 December 2026**

[Five design questions](DESIGN.md) · [Research checkpoint](DECISION.md) · [Detailed results](STATUS.md) · [Open the four-book reader](output/Vectorai-Zoom.html) · [Explore a learned field](output/Vectorai-Field.html) · [Try your own sentence](output/Vectorai-Quotations.html) · [Test all sixteen views](output/Vectorai-Passages.html) · [Short PDF](output/pdf/Vectorai-Checkpoint.pdf) · [Full research PDF](output/pdf/Vectorai-Research.pdf)

A reader asks why Alice cannot drink the wine. One excerpt says that there is only tea. A longer excerpt adds the offer and Alice's objection. A closer view opens the exchange in its original chapter. The central engineering question is how much of that work can be done **once per book**, how much depends on the **question**, and how much can be reused when the reader changes **level**.

[Research priorities and related work](RESEARCH.md) · [Evaluation criteria](PROTOCOL.md) · [Mathematics and proofs](THEORY.md) · [Run the experiments](REPRODUCE.md) · [Corrections](CLARIFICATIONS.md)

[Latest results and what changed](LATEST.md) · [Acceptance tests](GOALS-UPDATE.md) · [Remaining work](GAPS.md)

## Where to start

| What you want to understand | What to read first |
|---|---|
| How much of a book does the reader need to show? | [The 48, 112 and 224 word tests](evidence/GUTEN.md), [ranking the original text](evidence/GUTEN-RETRIEVAL.md), [choosing which parts to read](evidence/GUTEN-INSPECTION.md) and [time in a live service](evidence/GUTEN-LIVE.md) |
| Could we show two excerpts for the same price? | [A charge for every jump](evidence/BIND.md), [an exact field for one million phrases](evidence/BIND-SCALE.md) and [the budget transformation](THEORY.md#798-paying-for-an-address-by-extending-each-interval) |
| Does an early vote help on new material? | [29 articles and 534 questions](evidence/VANTAGE.md), [fixed design](VANTAGE.md) and [time including preparation](results/vantage_summary.csv) |
| Can we predict the value of unread regions? | [Independent validation selection and all 33 fixed counts](evidence/DEFER.md), [deferred calculation](THEORY.md#809-commuting-the-choice-of-a-reader-with-the-construction-of-a-forecast) and [time test](DEFER-LIVE.md) |
| Does question-dependent spending beat random variation? | [The cost of the same evidence versus meeting the quality floor](evidence/DEFER-PRICES.md) and [all 65 fixed choices](DEFER-PRICES.md) |
| Which policy returned the words first? | [Fifteen live readers compared on 60 books](evidence/DEFER-LIVE.md) and [time by component](results/defer_live_components.csv) |
| Can we skip book embeddings? | [Five position-based searches](evidence/SPARSE.md), [all 33 reading budgets](evidence/SPARSE-PATHS.md), [the best fixed mixtures](evidence/SPARSE-VIEWS.md) and [the accelerated writer](evidence/SPARSE-WRITE.md) |
| Does the quicker book writer change the decision? | [12 services and the preparation bill](evidence/SPARSE-LIVE.md), [positions that moved](results/sparse_live_origin.csv) and [time with an open or new index](results/sparse_live_limits.csv) |
| How much does it cost to keep every possible quotation? | [Two bits per word and a few counts](evidence/PUNCT.md), [proof of the exact positions](THEORY.md#823-enumerating-all-quotations-belonging-to-one-region) and [time and space](results/punct_summary.csv) |
| Can we query a word table at several resolutions? | [The continuous equation, paired search and memory cost](evidence/RADIAL.md), [results after neural reads](evidence/RADIAL-VIEWS.md) and [why the calculation commutes](THEORY.md#820-project-before-solving) |
| Can we encode both reading levels in a single pass? | [Contextual directions and search](evidence/POOL.md), [complete quotations at 48, 112 and 224 words](evidence/POOL-VIEWS.md) and [the price of the strongest fixed mixture](results/pool_prices.csv) |
| How much does that save with a new book? | [Thirty timed services](evidence/POOL-LIVE.md), [what happens as reuse grows](results/pool_live_reuse.csv) and [time saved around the networks](evidence/SPRUCE.md) |
| Does refining the same field recover more information? | [Precision, storage and proof costs](evidence/GROVE.md), [1, 2, 4 or 8 cells with the same decoder](evidence/GROVE-VIEWS.md) and [the paired changes](results/grove_resolution.csv) |
| How much faster is the same delivery? | [Twelve live services with the same decisions](evidence/SPRUCE-LIVE.md) and [time left in neural calls](results/spruce_live_components.csv) |
| Can we stop after reading just the leading bits? | [Exact winning cells with less access](evidence/WILLOW.md), [lossless description](THEORY.md#838-a-lossless-direction-whose-first-bits-give-an-approximation) and [full timing panel](results/willow_summary.csv) |
| Would a smaller reader be good enough? | [Thirteen models](evidence/BIRCH.md), [paired training objectives](results/birch_matched.csv) and [what changed when we repeated the teacher](evidence/BIRCH-CROSS.md) |
| Can a cheaper model replace the main neural reader? | [On the same 9,040 reads](evidence/BIRCH-LIVE.md), eight layers saved 7.66 seconds and lost 84 matches. Two rounds with twelve layers were both faster and more accurate. |
| Can we put a price on a possible reply? | [A diffusion model of future scores](evidence/CEDAR.md) used 613,992 joint input tokens for 2,701 matches. Shuffling the budgets within each book would give 2,629.5 on average. |
| How much does high precision cost? | [Integrating possible winning scores](evidence/ALDER.md) chose the same counts 9.84× faster at 128 bins and 228× faster at 4,096. [The continuous case](results/alder_paths.csv) made the same purchases as 128 bins for the main two-round reader. |
| Can we learn the value of the next passage directly? | [Learning from signed changes](evidence/LARCH.md) with a [heat equation](THEORY.md#855-what-diffuses-between-two-requests) favored a uniform decision on all 1,800 questions. |
| How much of each new question can stop early? | [Changing twelve positions per layer](evidence/ELM.md), [31 other articles](results/elm_summary.csv) and [the derivative](ELM.md#scientific-question) |
| How much did a better reading plan save in actual delivery? | [Thirty services on 60 prepared books](evidence/CEDAR-LIVE.md), [times for each stage](results/cedar_live_components.csv) and [the changing quality floor](results/cedar_live_limits.csv) |
| Can we train the reader to protect uncommon expansions? | [Numerical design and actual text](evidence/HICKORY.md) · [Word overlap](results/hickory_summary.csv) · [Independent encoder](results/hickory_semantic_summary.csv) |
| Can we plan several possible depths for each word? | [Worked example, proof and timing](evidence/OAK.md) · [A two-block solution](native/oak.cpp) · [General case](native/oak_more.cpp) |
| How much of preparation can run at the same time? | [Time and exact output checks](evidence/FIR.md) · [Schedule selection](results/fir_choice.csv) · [Where the numbers disagreed](results/fir_equal.csv) |
| Can we identify words that change the reader’s answer? | [Whole-reader derivative](evidence/ROWAN.md) · [Checks against attention and a window](results/rowan_agreement.csv) · [Effect of a large change](results/rowan_calibration.csv) |
| How many possible levels can we support? | [2,048-level numerical test](evidence/JUNIPER.md) · [Stabilized comparison](evidence/REDWOOD.md) · [Time to threshold](results/redwood_threshold.csv) |
| Can the faster pipeline reproduce the original scores? | [Preserving 4,096-row groups](evidence/CYPRESS.md) · [Transfer times](results/cypress_transfer.csv) · [Verification](results/cypress_check_equal.csv) |
| Can a small model find important context before a full read? | [Predict the context field](evidence/MAPLE.md) · [Paired results](results/maple_differences.csv) |
| What distinctions can one field remember? | [Two records with identical word probabilities](evidence/WALNUT.md) · [Sharp worst-case errors](results/walnut_certificates.csv) · [Rank checks](results/walnut_rank.csv) |
| Does exact word memory save space on real quotations? | [Counting distinctions across 2,020 passages](evidence/ACORN.md) · [Results by width](results/acorn_summary.csv) |
| Does predicted influence help with human answers? | [Choosing 0, 6 or 12 layers](evidence/PINE.md) · [Paired F1 gains](results/pine_differences.csv) · [All 50 variants](results/pine_summary.csv) |
| Can one high probability settle the best quotation? | [Sharp cutoffs from answer lengths](evidence/OLIVE.md) · [6,524 exact checks](results/olive_laws.csv) |
| Can we shorten a paid verification? | [360,448 recorded replies](evidence/YEW.md) · [Heat extension](evidence/ASH.md) · [Adaptive depth](evidence/PEAR.md) |
| Does maximizing expected word overlap pay? | [2,048 questions and five readers](evidence/PLUM.md) · [Human scores](results/plum_summary.csv) · [Stopping times](results/plum_time_summary.csv) |
| Can a phrase of zero probability be the unique best answer? | [The red apple example](evidence/LIME.md) · [Exact comparisons](results/lime_counts.csv) |
| Can we avoid storing all candidate phrases? | [Compact index and sharp stops](evidence/BEECH.md) · [Times](results/beech_summary.csv) · [Verified probabilities](results/beech_check_weights.csv) |
| How much can a live query trust stored keys? | [The exact rule and all 1,296 examples](evidence/CHESTNUT.md), [fixed and variable weights](THEORY.md#904-what-changes-if-the-cached-words-cannot-split) and [the resolution test](results/chestnut_steps.csv) |
| Can words leave the reader yet still send useful messages? | [Precomputed and true joint context](evidence/ASPEN.md), [costs](results/aspen_resources.csv) and [what survives exactly](THEORY.md#900-treat-an-inactive-word-as-a-boundary-condition-on-a-trajectory) |
| What if a word can still speak once after we stop updating it? | [One final message](evidence/POPLAR.md), [both cuts](results/poplar_summary.csv) and [the local identity](THEORY.md#906-one-final-message-at-the-boundary-of-a-layer) |
| Does training on complete valid phrases pay? | [Matched continuation](evidence/LAUREL.md), [loss optimum](THEORY.md#908-learning-from-all-admissible-quotations) and [both primary comparisons](results/laurel_paired.csv) |
| How much can better scheduling recover? | [Reorder once](evidence/SEQUOIA.md), [exact two-group exchange](THEORY.md#912-an-exact-exchange-of-two-arbitrary-groups) and [432 schedules](results/sequoia_summary.csv) |
| Can groups of 32 alone bring the work below half? | [Proof and concrete partition](evidence/TEAK.md), [capacity criterion](THEORY.md#913-which-full-rectangles-can-serve-the-entire-set-of-requests) and [public data](results/teak_shapes.csv) |
| Did half the arithmetic cut the elapsed time in half? | [Device trial](evidence/HEMLOCK.md), [fixed first-group choice](results/hemlock_choice.csv) and [all times](results/hemlock_summary.csv) |
| Why does a perfect ranking still fail? | [The four-source budget ceiling](evidence/DAHLIA.md), [what exact quotations can score](evidence/WISTERIA.md) and [sampling an attention response](evidence/JASMINE.md) |
| Where do complete quotations still go missing? | [Differentiating a real reader and certifying the best path](evidence/AZALEA.md) · [Repair costs, reference answers and cue losses](evidence/CAMELLIA.md) |
| How much location detail establishes which display wins? | [Coarse interval answers](evidence/ANEMONE.md) · [Adaptive verification](evidence/ASTER.md) |
| Does the integral contribute more than an endpoint derivative? | [14,400 inspections with three matched fits](evidence/MAGNOLIA.md) and [the protected-only comparison](results/magnolia_audit.csv) |
| Does preserving a negative sentence ensure a correct answer? | [Moving one word, repairing the answer and checking applicability to human questions](evidence/HYACINTH.md) |
| Can a short field tell us which earlier answer to retain? | [A bound through a trillion possible answer lengths, 19 held-out works and a direct control](evidence/LILY.md) |
| Does replanning checks after each reply help? | [Exact differences for 1,800 requests and three ways of pricing work](evidence/VIOLET.md) |
| Must a verifier inspect both entire answers? | [CROCUS](evidence/CROCUS.md) and [ZINNIA](evidence/ZINNIA.md) reduced ideal checks from 4,341 to 3,383 on 1,800 requests. With the new alternatives no correct ordering can halve any of the three bills. |
| Did the two-person rule help on unrestricted negation? | [LILAC](evidence/LILAC.md) found zero eligible items out of 7,240. The small reader got every available version right for 209 of 2,057 questions. |
| Does a better probability law give better evidence? | [GARDENIA](evidence/GARDENIA.md) improved squared error for all 1,800 questions. It located 712, 1,034 and 1,218 complete quotations against the strongest 714, 1,062 and 1,238. |
| Does an exact reading every eight words recover the hidden changes? | [Across 16 fitting passages](evidence/PETAL.md) it revealed 42.1% of the total variation. Interpolation changed 43 of 1,370 hidden judgments. An alternative execution layout preserved the sampled logits. |
| Could a perfect stopping rule halve the queue's cost? | [The recorded first replies](evidence/RUE.md) require at least 4,558 perfect corrections. The remaining budget at the measured mean price buys 2,450. |
| Does a model's confidence locate useful content? | [ORCHID](evidence/ORCHID.md) added +0.005 points on 1,044 papers over exactly matched attention. The 95% interval includes zero. A wider check found 119 omitted markers in 95 displays. |
| As the source grows, does the answer improve? | [FREESIA](evidence/FREESIA.md) added 538 complete quotations yet answer F1 fell from 15.16 to 14.90. [PEONY](evidence/PEONY.md) checked 1,761,705 legal paths. With the answers given, selecting the best nested path could score 23.47 against the current mean of 15.09. |
| Can comparing replies improve book answers? | [Answers, support and the price of reading all alternatives](evidence/POPPY.md) and [controls matching answer length](evidence/THYME.md) |
| Could we reproduce those votes with half the observations? | [When all rivals must be ruled out by the same purchases](evidence/VERBENA.md) and [an alternative targeting answer quality](CRESS.md) |
| Can training on edits teach a reader to change its answer? | [Whole sentences, all 7,240 CondaQA items and paired passage tests](evidence/BLUEBELL.md) |
| Does choosing observations by their expected impact pay? | [The complete price and quality comparison](evidence/CRESS.md), [fixed mixtures](results/cress_paired.csv) and [the matched quality floors](results/cress_floors.csv) |
| What if a reader just repeats the question? | [Word overlap beyond the question](evidence/SALVIA.md), [independent record check](results/salvia_copy.csv) and [counterexample](THEORY.md#954-separating-overlap-with-a-question-from-words-contributed-by-its-reply) |
| Does a finer response curve find more evidence? | [Whole-book comparison](evidence/TULIP.md), [layer and grid changes](results/tulip_signal_test.csv) and [paired results](results/tulip_paired.csv) |
| Could the reader point to an answer already in view? | [The best legal highlight and the one actually chosen](evidence/DILL.md), [paired controls](results/dill_paired.csv) and [a learned alternative](MARIGOLD.md) |
| What if the reader predicts the value of each answer word? | [MARIGOLD](evidence/MARIGOLD.md) raised mean F1 from 25.57 to 33.56. Current direct competitors reached 34.05. [CARAWAY](CARAWAY.md) adds a separate human evaluation with 7,830 full pages. |
| Is the reference even present in the book? | [The exhaustive search](evidence/CILANTRO.md) found only 36 of 1,800 reference answers anywhere as normalized sequences. Only 33 fit the protected rule. The current reader found six. |
| Does a field help choose a passage on a full page? | [The selection panel](evidence/CARAWAY-LOCATE.md) found the correct long answer first for 203 of 887 questions versus 190 for the best direct control. At 16 proposals it trailed by one. |
| What was missing before the answer decision? | [On 887 selection questions](evidence/CHERVIL.md), the reader saw the required words for 279 of 305 literal short answers. Its proposal list contained just 178 exact answers. The joint field lost to direct decisions. |
| Will an accurate pointer follow from simply displaying more words? | [FENNEL development](evidence/FENNEL-SELECTION.md) showed 151 then 203 complete marked answers on 887 full pages. Exact pointers changed from 49 to 50. Strong direct alternatives won. |
| What changed on 7,830 human questions? | [The full-page reader](evidence/CARAWAY.md) showed [508 more complete answers](evidence/FENNEL.md) as the view grew, but identified just 22 more literal addresses. [Earlier words](evidence/ANISE-LIMITS.md) ruled out 171 of the final 208 losses to independent placement. |
| Can jointly planning the three displays recover answers? | [ANISE](evidence/ANISE.md) recovers 142 at 224 words and loses 12 at 48. Starting with the largest is just as competitive. |
| Can additional examples teach exact boundaries? | [CUMIN](evidence/CUMIN.md) finds both endpoints on 965 of 1,499 held-back supplied passages, up from 559. |
| Will a larger radius recover the missing evidence? | [SORREL](evidence/SORREL-LIMITS.md) finds only 34 possible recoveries around the leading proposal at 48 words versus 596 with a choice among all proposals. |
| Can correcting probabilities still cost answers? | [The exact repair](evidence/SORREL-ORDER.md) reduces combined loss on 6,797 pages and worsens none, yet the leading containment choice loses 26 hits on balance. |
| Can fine answer positions share a solver state? | [TARRAGON](evidence/TARRAGON-RESOLUTION.md) groups 247,106,150 source states into 1,635,944 cells with exact recovery conditional on the source weights. |
| Does a better answer list transfer to unfamiliar articles? | On [887 selection questions](evidence/BORAGE-SELECTION.md) the reader improved by 6.22 F1 points. [Choosing the interval field](evidence/TARRAGON-SELECTION.md) and [transferring without refitting](evidence/GINGER.md) exposed losses in supported answers. [More complete answers](evidence/TARRAGON-ENGLISH.md) came at a cost in context. |
| Will a larger reader change its answer when a negation changes? | [DAISY](evidence/DAISY.md) answered all edits in 23.84% of groups across widths. The strongest ordinary choices reached 24.02%. |
| Can new source positions matter more than a better score? | [BASIL](evidence/BASIL.md) found 394, 325 and 271 more opportunities after [SAFFRON](evidence/SAFFRON.md) kept all earlier whole passages. [Training](evidence/BORAGE.md) and [resolution](evidence/TARRAGON.md) helped relative to their own controls. [SUMAC](evidence/SUMAC.md) improved source choice over an older model but still lost to full reading. |
| Does exact search with more predicted answers solve the placement problem? | [PEPPER](evidence/PEPPER.md) retained the earlier passages. Expanding from 256 to 768 events added just two answers at 224 words and none at the smaller sizes. |
| Can training use the same distracting passages as deployment? | [ALMOND](evidence/ALMOND-INPUTS.md) covers 12,394 questions after exclusions. Four blind crops include all answer components for 342 of 471 annotated checking questions, sixteen for 430. |
| Can half a read beat query-independent work? | [MANGO](evidence/MANGO.md) gained 5.31 F1 points at equal count and missed the answer floor by 2.12. At two reads the equal-count gain disappeared. |
| Does extra computation help against more fixed policies? | [QUINCE](evidence/QUINCE.md) expands the comparison to 54,404 entries. The half-read policy keeps a 5.18-point F1 advantage but misses both hard-case limits. The cheapest qualifying mixture fell to 1.5016 reads. |
| Which questions need a second passage? | [PAPAYA](evidence/PAPAYA.md) tried 1,536 purchases on 2,048 questions. Capping each search at two lifted F1 to 84.37, 2.69 points above the best equal-work mixture. The floor is 85.15. |
| Does the lead survive a different mix of requests? | [GUAVA](evidence/GUAVA.md) rebuilt the queue in 10,000 paired samples. The cap of two kept a gain of 2.69 [1.06, 3.48] against the best equal-work mixture. |
| What if the next passage must compete with a different question? | [LYCHEE](evidence/LYCHEE.md) gained 2.93 [1.91, 3.49] F1 at equal work. At 1,536 calls it missed the second queue’s floor by 0.54 points. At 1,664 the counted advantage fell to 1.85×. |
| Can a better choice of words fix the hard cases? | [FIG](evidence/FIG.md) found an answer-key ceiling of 62.13 on the first hard group with the same passage. Returning to already available replies can meet all four floors in principle. |
| Does training on complete edits help negation? | [MYRTLE](evidence/MYRTLE.md) preserved all answers through expansion in 292 of 2,057 groups versus 336 after ordinary training. Extra sensitivity introduced new false changes. |
| Can we meet the quality floor on both queues? | [MINT](evidence/MINT.md) met all four one-point averages on both at 1,664 paid calls apiece. The second queue now permits only 1,535 for a twofold reduction against the stronger fixed mixture. |
| Can insurance for low-ranked evidence buy back 160 calls? | [APRICOT](evidence/APRICOT.md) spent 1,504 calls at 83.95 F1. The first-queue selection reached 84.96 on the second queue but its hard-group score fell to 34.00. |
| Does combining readers help preserve negation? | [LAVENDER](evidence/LAVENDER.md) beat all 462 earlier policies at each width, then lost to ordinary ensembles with the same observations. |
| Can word agreement get the count below half? | [NECTARINE](evidence/NECTARINE.md) led the equal-count mixture by +3.17 F1 at 1,535 calls but missed the overall and difficult-case floors. |
| Can six copied tokens give a better quote address? | [HAZEL-FIRST](evidence/HAZEL-FIRST.md) found 30 starts against 20 at one token on 120 training requests. Only 14 preferred continuations at the first conditional start had both exact endpoints. |
| Can a passage extend beyond the observed excerpt? | [SYCAMORE check](evidence/SYCAMORE-CHECK.md) · 487 fitting targets inside the measurement, 539 possible with the answer key and a 224-word extension. |
| What did protecting every sentence cost? | [SYCAMORE rehearsal](evidence/SYCAMORE-PILOT.md) · Zero lost words across 69,120 fitting paths. The 48-word ceiling fell from 59 to 56 of 120. |
| [Can the reader see the change in meaning?](evidence/THISTLE.md) | Identical excerpts made 333 groups impossible at 48 words and none at 224. Having visible evidence still left 734 missed changes of verdict at full width. |
| [Can edits teach the reader what to reveal?](evidence/CATNIP.md) | Exposure at 48 words rose from 1,722 to 1,780 groups. The strongest direct selector reached 1,784. |
| [Which answer should the reader pick from a full page?](evidence/ALMOND.md) | Short F1 rose from 34.87 to 41.70. Direct reading reached 41.74. Fixed screens gained 80, 83 and 56 complete answers and still trailed all three direct maxima. |
| Can a better estimate of the current answer halve expensive calls? | [PANSY](evidence/PANSY.md) passed the four one-point means at 1,535 calls on each of two 2,048-question queues with a selected conventional rule. The primary missed. |
| Does halving the read count survive a change in articles? | [SUNDEW](evidence/SUNDEW.md) found the four one-point quality means and twofold price held together in 80 of 10,000 resamples of the second queue at 1,535 reads. Equal-work F1 improved in all 10,000. |
| Can one tentative answer direct the work? | [CHERRY](evidence/CHERRY.md) cut compact scoring to one candidate per question with 85.39 vs 85.37 F1 on the second queue. Only 86 of 10,000 resamples kept the four quality and twofold price conditions together. |
| Can sequential purchases be batched safely? | [AMARANTH](evidence/AMARANTH.md) issued 1,535 paid actions in 15 and 13 dispatch rounds on recorded replies. The sets and returned choices matched the literal sequence in all 56 comparisons. |
| Why do short and long displays fall behind? | [GINKGO](evidence/GINKGO.md) attributes most of the short-screen difference to broader sentence protection. At 224 words the main cost is preserving earlier words. Even with an answer key the existing proposals cannot name everything the best direct screens show. |
| Could one longer answer be enough? | [MULBERRY](evidence/MULBERRY.md) found a one-span limit of 2,809 with the key at 224 words. Six short spans allow 2,935, against 2,848 actual direct screen hits. |
| Can we identify complete answers from the larger set? | [LUPINE](evidence/LUPINE.md) reached 36.05 F1 against 41.74 direct. [CHICORY](evidence/CHICORY.md) found that even a perfect component count could rescue just 49 of the 198 multi-part answers with unchanged boundary scores. |
| Can omitted words supply enough context? | [LINDEN](evidence/LINDEN.md) gave 86.91 against 86.81 F1 without the extra messages. The best of 95 methods with no more active and padded arithmetic gave 87.03. |
| Can exterior and interior boundaries be learned separately? | The [OREGANO pilot](evidence/OREGANO-PILOT.md) found 308 eligible training lists. The forward calculation, derivative and repeated device updates passed the checks. |
| Will visible negation change the reader's verdict? | [JONQUIL](evidence/JONQUIL.md) exposed 121 new groups at 48 words. Gains and losses from the newly visible and newly hidden evidence canceled. With all words visible it still missed 720 of 1,107 necessary changes. |
| Can a constant answer preference fix a missed edit? | [EDELWEISS](evidence/EDELWEISS.md) finds 443 misses that moved in the right direction and 270 in the wrong direction among 720 missed changes. The test proves a ceiling for one family of corrections. |
| Does training on the assignment of edits change the decision? | [HIBISCUS](evidence/HIBISCUS.md) recovered 533, 585 and 581 full groups. Direct controls reached 561, 609 and 608. |
| What was locked for the novel evaluation? | [SYCAMORE validation](evidence/SYCAMORE-CHOICE.md) chose a nested, full-sentence policy on 16 books. The best direct controls led at every width. |
| Can earlier replies improve later ones? | [BALSAM](evidence/BALSAM.md) found an advantage at 224 words in a restricted comparison, but the selected classifier never predicted unknown. |
| Can one threshold restore missing unknowns? | [CALENDULA](evidence/CALENDULA.md) proves a maximum of 555 complete groups versus the earlier 564 at 48 words for these 72 score families. |
| Can a reader tell when to withhold a particular yes or no? | [The primary rule](evidence/BEGONIA.md) restored 40 unknown answers at 224 words and displaced 75 right binary answers. Two retrospective direct controls reached 615 groups at 112 and 614 at 224. |
| Which words changed, and did they matter? | [Training pairs](evidence/LOBELIA-PILOT.md) exposed 822 pairs with different correct answers and the same 48-word inputs. [The list experiment](evidence/OREGANO-FIT.md) lowered development loss on multi-part answers. |
| Which extra observations recover all 10,000 queue resamples? | [PECAN](evidence/PECAN.md) proves the exact set. At 1,535 calls on the second queue, it needs 191 extra replies. The independent heap matched every step. |
| Did floating point differences change the result on edited passages? | [Fixing batch shapes](evidence/EDELWEISS-DEVICE.md) made 74,104 rows repeatable. [Refitting](evidence/HIBISCUS-CANONICAL.md) gave 533, 586 and 582 complete groups at the three widths. |
| Can the one-location reader actually run from raw text? | [CASHEW pilot](evidence/CASHEW-PILOT.md) reproduced every decision from two new builds. Thirteen full reads in five rounds answered ten questions. Seven used the compact result alone. |
| Which fixed competitors must the reader beat? | [MACADAMIA](evidence/MACADAMIA.md) verified eight competitors against the original observations. One can omit 1,953 of 2,048 compact predictions with no changed return. |
| Does training on full lists improve actual answers? | [Whole-answer evaluation](evidence/OREGANO-ANSWER.md) gained 2.83 F1 against the same rule and lost 4.68 to the strongest direct alternatives. Only one of 198 required lists reached the user. |
| Does the adaptive result survive delivery with raw strings? | [Two complete runs](evidence/CASHEW.md) reproduced the decisions. The gain against an equal-work mixture was +3.71 F1. Only 86 of 10,000 draws cleared the full one-point test. |
| Can counting fix the missing answers? | [The exact preference sweep](evidence/JUTE.md) proves the current winner at each count is insufficient at every word budget. A choice among source windows raises the pre-display ceiling by 647. |
| What could we recover by picking a different window? | [KAPOK](evidence/KAPOK-BANK.md) finds a possible exact location on 2,568 questions. Only 72 of the 198 required lists have a correct proposal. |
| Does a finer screen reveal more correct quotations? | [Eleven grids](evidence/KAPOK-GRID.md) show that a 64-word step loses 636 possible 48-word hits. A 16-word step loses only 21. |
| Which nested screens keep a whole answer visible? | [OREGANO](evidence/OREGANO-ZOOM.md) got 2,327, 2,582 and 2,805 on 7,830 pages. Expanding the matched direct comparison to 1,243 alternatives put the primary behind at every width. |
| Does training on every possible screen improve the predicted location? | [KAPOK predictions](evidence/KAPOK-PREDICTION.md) lost to the best of 382 direct rules by 27, 34 and 31 correct nominations. A new direct control led short-answer F1 at 41.86. |
| How close is a layout to optimal under its own predictions? | [MORINGA pilot](evidence/MORINGA-PILOT.md) reduced the remaining mean bound from 0.02153 to 0.00180 out of three. Eight of 128 integer solutions were provably optimal. |
| Does flattening the document make complete quotations impossible? | [NUTMEG](evidence/NUTMEG.md) recovered 62, 46 and 29 possible correct quotations with structural cuts and conservative cue protection. These are answer-key ceilings under changed boundaries. |
| Can we verify old and new services the same way? | [MACADAMIA fixtures](evidence/MACADAMIA-FIXTURES.md) reconstruct 786 delivered replies and 1,501 reads from 28 pilot receipts. |
| Can the answer reader supply its own search features? | [TAMARIND record](evidence/TAMARIND-READ.md) checks independent encodings of 12,445 paragraphs and 56,563 questions at five depths. |
| Does a more exact layout recover the answer? | [MORINGA displays](evidence/MORINGA-ZOOM.md) added 6, 4 and 6 complete answers at the three widths compared with one sweep. Direct methods still led. |
| Can the answer reader take over retrieval? | [TAMARIND](evidence/TAMARIND.md) brought 9,029 correct sources into the first eight, versus 9,213 for the old trained retriever on 9,498 requests. |
| Could a different budget rescue the twofold reading gain? | [BAOBAB](evidence/BAOBAB.md) tests every prefix. On the second archive even perfect stopping passed just 437 of 10,000 article draws at the one-point floor. |
| Can row boundaries preserve more answers? | [NUTMEG displays](evidence/NUTMEG-ZOOM.md) added 54, 47 and 24 at the price of changing the guard. Matched direct readers led at all three widths. |
| Will finer retrieval recover all the evidence? | [YARROW](evidence/YARROW.md) found the same contiguous tokens in 470 of 526 unavailable quotations. At rank twenty only 60 more exact hits are possible across 3,000 questions. |
| Does nesting itself cost recoverable book evidence? | [The actual views](evidence/YARROW-VIEWS.md) lost zero potential hits to nesting under cue protection. At 48 words 306 legal phrases occurred in no proposed view and 159 were available but missed. |
| Can all five retrieved passages supply evidence? | [MIMOSA inputs](evidence/MIMOSA-INPUTS.md) cover 5,917,822 word positions. Training can use 554 exact or 678 aligned examples without adding a single known passage. |
| Does training on the changed words win on development? | [Five matched English fits](evidence/LOBELIA-FIT.md) produced 370 complete group views with direction training and 363 with the added edit positions. |
| Does training the answer reader against word search close its retrieval gap? | [TAMARIND-RESIDUAL](evidence/TAMARIND-RESIDUAL.md) reached 9,009 of 9,498 sources in eight tries. The matched direct fit reached 9,042, the earlier retriever 9,213. |
| Can word order inside an interval add information? | [An eight-word construction](THEORY.md#1026-which-interior-evidence-can-an-endpoint-model-reproduce) proves a distinction from six controls. [16 fitted readers](evidence/MIMOSA-FIT.md) test whether it helps. |
| Do fewer refusals give a better view? | [On 480 development questions](evidence/MIMOSA-CHOICE.md) extra teaching lifted exact first decisions from 81 to 107, with both at 107 when forced. The original model had the better probability loss. |
| Which reader understands the most negation edits? | [Training on groups](evidence/LOBELIA.md) raised the counts to 644, 722 and 732 of 2,057. The proposed attention intervention lost to direct readers at every width. |
| Does more resolution help once the reader has 1,024 options? | [On development](evidence/MIMOSA-VIEWS.md) the sentence reader improved from 164, 278 and 311 literal hits with 16 candidates to 167, 286 and 322 with 1,024. Full integration tied those counts. |
| Can omitted words send a message once? | [The pilot](evidence/HORNBEAM-PILOT.md) reproduced 2,240 responses. Even the masked comparison changed 154 of 320 pair scores at half precision. |
| Does signed area encode something the direct reader cannot see? | [For three views](THEORY.md#1030-can-a-direct-reader-reproduce-the-order-of-three-observations) it is a quadratic in four observations. [All 7,240 histories](evidence/PALMETTO-INPUTS.md) verified that identity. |
| Where did the correct quotations go? | [First 1,024 possible spans](evidence/MIMOSA-FORECAST.md) contained 1,409 targets. Of those, 976 ranked below the best nonempty prediction. |
| Does it help to know which reader changed first? | [Eleven streams](evidence/PALMETTO.md) improved on older systems. Direct methods using the same evidence led at all widths. |
| Can one repair fix the smaller reader? | [Skipped-word experiment](evidence/HORNBEAM.md) gave 86.31 F1 with interpolation, 86.62 with fresh skipped states and 86.91 without another message. |
| What does it cost to isolate each sentence? | [Subset census](evidence/LANTANA-INPUTS.md) counts 833,426 readings for 7,240 requests. A shortcut takes 116,665 for progressive expansion. |
| What can the visible words rule out about an unknown quotation? | [On 480 book questions](evidence/ACACIA-INPUTS.md), all 119,370 distinct displays admitted a total of 621,457 different patterns of success. |
| Will all 31 services make the same decisions twice? | [The rehearsal](evidence/MACADAMIA-REHEARSAL.md) verified 1,054 replies and zero changes in the answers or the work charged. |
| Can we predict quotation coverage before choosing a display? | [On development books, fitted models lowered mean squared probability error from 0.192014 to 0.170568.](evidence/ACACIA-FORECAST.md) |
| Does a guaranteed improvement in probabilities place better quotes? | [Errors fell for all 480 development questions, but the short display lost six quotes.](evidence/ACACIA-DECISION.md) |
| How much does resolving more spans help on the comparison books? | [From 16 to 1,024 possibilities came 7, 29 and 70 extra quotes. Beyond 1,024 came 0, 0 and 1.](evidence/MIMOSA-BOOKS.md) |
| Can every possible previous quotation be protected? | [Yes. With that restriction even the oracle can recover only 0, 1 and 2 additional marks in the current menu.](evidence/DOGWOOD.md) |
| What must change to improve quotation coverage? | [On development books the whole-source oracle had to replace up to six draft words at each width to match all three direct totals.](evidence/IRONWOOD.md) |
| Can moving repeated text lift the ceiling? | [Across 480 development questions there were zero extra hits from allowing duplicate locations anywhere in the book.](evidence/BANYAN.md) |
| How much of the source can an attention reader share? | [At depth five, 7.67 million prefix tokens reduce to 4.98 million with perfect grouped reuse.](evidence/HEATHER-INPUTS.md) |
| Does directing the same number of reads lower the bill? | [Two complete runs](evidence/MACADAMIA-TIME.md) on 2,048 questions gained 3.82 F1 [2.95, 4.79] at 1,535 reads. The primary took 16.37 seconds, compared with 14.36 for that fixed assignment and 20.72 for the fastest fixed policy qualifying on four measures. |
| Which reader qualifies if we require only answer and source accuracy? | [The same clocks with two limits](evidence/CAPER.md) admitted a fixed policy in 15.17 seconds. Zero of 10,000 article resamples gave a qualifying twofold win against all competitors. |
| Can a word peak between two attention measurements? | [Fitting pilot](evidence/HEATHER-PILOT.md) found an interior peak at 98 of 624 inspected coordinates. The largest missed peak dropped from 0.00360 to 0.000032 with 16 intervals. |
| Does measuring every sentence combination improve meaning? | [On 328 development groups](evidence/LANTANA-CHOICE.md) the selected integral with variation got 128, 144 and 149 completely right, versus 133, 146 and 149 for a direct subset summary. |
| Which quotation scores can we recover from the marginal distributions? | [Exact bounds](evidence/HOLLY.md) for all 961,932 small record and display pairs with cells no longer than the legal quotation limit. Larger cells can require incompatible pairings. |
| Which part of the quotation did it pay to measure? | [On 60 novels](evidence/SYCAMORE.md), extending the opening through six tokens gave +1.83 points [1.00, 2.70] on average. Direct policies with the same observations led at all three widths. |
| What was the effect of using every possible span? | [The last step](evidence/MIMOSA-PAIRED.md) gained one hit in 5,400 screens at the cost of 38,238 additional solver calls. The strongest earlier reader still led at every width. |
| When is a nested answer certain before its score is known? | [Every small decision matched](evidence/HOLLY-PATH.md). With one coarse cell the ordered bounds cut extra lookups from 9,661 to 2,678. Canceling shared runs added no saving there. |
| Can a safer forecast change the wrong words? | [On 60 novels](evidence/ACACIA-BOOKS.md) the certified update reduced probability error for 1,799 requests. Just 61 of 3,001 altered displays changed whether the whole quotation appeared. |
| Can a later rewrite catch up while keeping the original words? | [Even using the answer key](evidence/PROTECTION-BOOKS.md), at 48 and 112 words the best evidence still fell short of the registered leaders. Allowing repeated literal copies made no difference. |
| What if nearly all decisions can be settled from a grid? | [Two-word cells](evidence/HOLLY-BOOKS.md) settled 1,765 of 1,800 choices before refinement. The direct calculation selected the same words in 0.608 seconds versus 8.555 with construction charged. |
| Which gains can we attribute to the original idea? | [Rechecking 28 inputs](evidence/LINEAGE.md) separates writing, generated reading, nested selection, timed delivery and external comparisons. |
| How much of the book result depends on the field? | The [public score check](evidence/GUTEN-AUDIT.md) recovered 2,001 first hits. A [direct distance calculation](evidence/GUTEN-CONTROLS-INPUTS.md) matched the earlier method in 4,323,000 regions. |
| Could another reader also link distant evidence? | [386 nested policies](evidence/NOVEL-CONTROLS.md) reproduced 54.27% at 4,096 words. A direct alternative on the same 512 proposals reached 54.51%. Two extra checks on each of the top 32 led to 55.25%. |
| Can we return the words without knowing their exact score? | [When unseen replies cannot change what is shown](evidence/VETO.md), [minimum costs](results/veto_limits.csv) and [proof](THEORY.md#804-paying-for-the-display-alone) |
| Did the one-read budget lower actual service time? | [30,000 questions on the device](evidence/QUEUE-LIVE.md), [what the proposal costs](evidence/FAST-QUOTE.md) and [where it stopped helping](evidence/SQUADSHIFTS.md) |
| How to encode a book and a new question | [The five design questions](DESIGN.md), [preserving attention responses](evidence/TANGENTS.md) and [what a second model draws](evidence/BRUSH.md) |
| Can we query a compact record after discarding the book's original vectors? | [What the derivative learns](evidence/RAYS.md), [locating a paragraph](evidence/BEARINGS.md), [the first compact reader](evidence/COMPASS.md), [rare words](evidence/CARRIERS.md) and [matching the available precision](evidence/WIDTHS.md) |
| Can we anticipate where future queries will look? | [First-layer response errors](evidence/ORBIT.md), [the cost of unequal heads](evidence/GROUPS.md), [a stronger comparison](MATCH.md) and [selective continuation](SPINE.md) |
| Does the replacement work once new words arrive? | [The best answer across a continuum](evidence/SEAM.md), [testing real continuations](evidence/SEAM-FIRST.md) and [the numerical correction](evidence/ANGLES.md) |
| Does the answer improve as more evidence appears? | [Corrected novel comparison](evidence/TURN-REVISED.md), [all possible title resamples](PERCENTILE.md) and [the original generation study](evidence/TURN.md) |
| How much of the ideal opportunity can a trained reader use? | [1,549 of 1,552 original decisions at 1.293× in arithmetic](evidence/COUNCIL.md), [training](COUNCIL.md) and [equation](THEORY.md#780-learning-a-causal-path-of-opinions). The best fixed model led on human accuracy. |
| Could perfect foresight make early exits sufficient? | [The primary forecast needs 118 changes to halve the arithmetic](evidence/CREST.md), [design](CREST.md) and [proof](THEORY.md#777-the-most-an-ideal-stopping-decision-can-save). |
| Can a smaller memory answer new questions about a whole story? | [86 stories, 1,552 questions and 32 readers](evidence/HORIZON.md), [design](HORIZON.md), [scoring](HORIZON-GRADE.md) and [the stopping guarantee](VELOCITY-LIVE.md). Eightfold more keys gained 8.89 points. No reader halved total cost at comparable accuracy. |
| Can we shrink the memory and process fewer new words? | [43 readers on four training stories](evidence/MATCH.md) and [the early decision rule](VELOCITY-RULES.md) |
| Do bounded messages preserve answers in a complete story? | [One to sixteen steps on four stories](evidence/BARY-TRIAL.md) and [the measurement plan](BARY-TRIAL.md) |
| Can finer integration lose information? | [An exact counterexample and a conservation rule](evidence/BARY.md) |
| Does the same memory give the same answer when heads are regrouped? | [Placing the question at fixed positions](evidence/MATCH-DRIFT.md) |
| Does the protection work when the last block changes size? | [All 39 changes and all 156 requests](evidence/STABLE-RISK.md), [paired times](results/stable_risk_pairs.csv) and [public replay](experiments/stable_risk_replay.py) |
| How much does protecting short blocks cost? | [Online measurements and the missing cases](evidence/STABLE-ONLINE.md#what-happened-on-the-device) |
| Did the planned reuse save actual time? | [Every generated answer on eighteen sessions](evidence/STABLE-LIVE.md) and [the measurement plan](STABLE-LIVE.md) |
| Can a reader reuse work without seeing the next view in advance? | [Six tokens that changed an answer](evidence/STABLE-TAIL.md) and [preserving short final calls](evidence/STABLE-ONLINE.md) |
| Can four views share exactly the same computation? | [The optimal placement of shared block boundaries](evidence/STABLE.md) |
| Can a small field serve the actual language model? | [Changing all 36 layers](evidence/FOLIO.md) and [the numerical mask audit](evidence/TRIANGLE.md) |
| How much work survives even perfect prefix compression? | [Dense arithmetic limits](evidence/PREFIX.md), [the all-layer reader](FOLIO.md) and [the rotary position test](ORBIT.md) |
| Does it work on larger books? | [Measuring 16 editions of 15 works](evidence/SHELVES.md), [proving when it is safe to skip a passage](evidence/WATER.md) and [starting from a stronger reader](evidence/VERTICES.md) |
| How much detail must a new question open? | [The last necessary passage](evidence/LAST.md), [opening individual word matches](evidence/NEIGHBORS.md), [measuring whole requests](LAST-CLOCK.md) and [teaching two smaller encoders](evidence/TWINS.md) |
| Can we remove the cost of the original question encoder? | [A live query in 3.09 ms](evidence/RAPID.md) and [a joint decision for two levels](evidence/RIVER.md) |
| Can we compare a passage with a whole novel instantly? | [The same 1,953 lists with 10.38× faster normalization, and a cheaper alternative](evidence/SPECTRUM.md) |
| Can we skip a review without dropping evidence? | [Simulating three judgments](evidence/ROOTED.md), [preserving all the selected passages](evidence/CARRY.md) and [a limit on the total saving](evidence/TARIFF.md) |
| Can scale reveal information we missed? | [Searching outside the first 512](evidence/RECIPROCAL.md) and [measuring every width from 1 to 512](evidence/BREADTH.md) |
| Can we shorten a list of candidates? | [Matching the original 512-place evidence targets at 247 places on average](evidence/EXTENT.md) |
| Can a history of questions help? | [Testing a 16-number record for each address and protecting the first 96 places](evidence/FLOCK.md) |
| Can we check early answers in arrival order? | [An equation for the value of future checks and a finite guarantee on errors](evidence/SENTRY.md) and [the price of protecting late answers](evidence/SHIELD.md), with [a way to resume early decisions](evidence/RESUME.md) and [a proof of the minimum cost](evidence/CURTAIN.md) |
| Can a new opening halve repeated answering time? | [14 readers on 30,000 requests](evidence/COURIER.md) and [the best possible choice at every shared reading speed](evidence/UNION.md) |
| How much must a routing signal tell us? | [Five actions on 30,000 questions](evidence/CHANNEL.md) and [the limits of a single message](evidence/SIGNAL.md) |
| Can we choose a useful set of passages first? | [The 30,000-question comparison](evidence/BEACON.md), [the expected value of a set](evidence/BEACON-DESIGN.md) and [what the reader can see](BEACON.md) |
| Does the one-read queue cut end-to-end time in half? | [Service comparison](QUEUE-LIVE.md), [decision rehearsal](results/queue_live_parity.csv) and [time budget](THEORY.md#740-a-necessary-improvement-for-an-end-to-end-target). All nine checks reproduced the archived answer choices on 432 examples. The end-to-end comparison remains open. |
| Can we account for uncertainty without scoring every span? | [Fast proposal](evidence/FAST-QUOTE.md), [plan](FAST-QUOTE.md) and [derivation](THEORY.md#738-uncertainty-around-the-best-span-without-the-full-table). Moving sums took 32.85 ms against 203.98 for compiled enumeration on 3,072 questions. The faster implementation of the neural model and readout took 0.492 seconds against 0.651 for the same GPU model with a host path solve. |
| Does the one-read rule transfer to other domains? | [36,419 new requests](evidence/SQUADSHIFTS.md) and [the transfer plan](SQUADSHIFTS.md). It kept quality on two domains, missed the difficult groups on the other two and lost 0.23 points to the pooled equal-work fixed choice. |
| Can the same adaptive purchases run in fewer rounds? | [Concurrency and correction](evidence/RELEASE.md), [criteria](RELEASE.md) and [proof](THEORY.md#736-what-can-still-be-spent-on-one-question). On five queues a geometric schedule certified all 43,570 purchases in 87 rounds against 249. A more aggressive schedule broke exactness. |
| Can uncertainty over the proposed words pay for better decisions? | [One-read result](evidence/CONDUIT.md), [controlled substitutions](CONDUIT.md) and [derivation](THEORY.md#734-using-a-distribution-of-answer-spans-as-an-uncertainty-measurement). The primary passed all four pooled checks, missed them on each separate panel and lost on adversarial questions. |
| Can we enforce one full read per question on average? | [Who gets the reads](evidence/CAPACITY.md), [design](CAPACITY.md) and [proof for every queue](THEORY.md#731-a-single-price-that-enforces-a-queue-budget). On 30,000 questions all four quality means passed. Reallocating on each resample left the overall F1 bound 0.064 points short. |
| Can we average less than one full read without giving up difficult answers? | [Results and a diagnosis](evidence/ACCORD.md), [fixed design](ACCORD.md) and [proof of the decomposition](THEORY.md#729-what-can-change-when-the-final-vote-is-separate) |
| Can we link distant words through the question itself? | [Measured effect](evidence/JUNCTION.md), [coupled equation](JUNCTION.md), [solving it](THEORY.md#721-solving-the-joint-field-and-training-its-coefficients) and [the role of distance](THEORY.md#722-how-much-independent-information-can-pass-a-cut) |
| Could we skip the quotations we throw away? | [A rule with a guarantee and two forecasts](evidence/PLEDGE.md), [design](PLEDGE.md) and [a cost limit](THEORY.md#725-exact-lower-work-for-policies-that-may-skip-a-proposal) |
| What changes if we solve the equation during training? | [Extracting answer words](evidence/FEATHER.md), [training through the solution](THEORY.md#703-fitting-the-field-through-its-equilibrium) and [the paired comparison](FEATHER-QUOTE.md) |
| How much can one better quotation save? | [Pricing the first answer](evidence/DIVIDEND.md), [the price test](THEORY.md#719-how-cheap-must-the-new-model-be) and [design](DIVIDEND.md) |
| Is a full grid necessary to find a passage? | [100 books and 3,000 requests](evidence/GUTEN-FIELD.md), [question](GUTEN.md), [writer](GUTEN-READ.md), [sampling](GUTEN-FIELD.md) and [proof](THEORY.md#761-a-maximum-in-every-region-with-no-fine-grid). Checking 3.04% of the positions matched all peak scores and addresses. |
| Can the field recover every passage needed for an answer? | [1,007 questions from educators](evidence/FABLE.md), [training](FABLE-FIT.md), [test](FABLE-TEST.md) and [proof](THEORY.md#756-representing-required-passages-as-a-flow). The gradient made planning 48× faster. Direct optimization gave similar quality. |
| Can we change which words count during a request? | [2.16× faster than full order, 1.15× over the next qualifying reader](evidence/GLINT.md), [plan](GLINT.md) and [proof](THEORY.md#782-the-signed-information-lost-by-an-early-vocabulary-projection) |
| How much do confidence checks cost? | [Timing all 32 chapter readers with the same optimizations](evidence/GLIDE-FAST.md) and [the measured costs](results/glide_fast_pieces.csv) |
| How early can we recognize a chapter? | [94.70% with 35.75% of description words](evidence/GLIDE.md), [policy selection](GLIDE.md) and [proof of the correction](THEORY.md#774-seeing-the-end-is-a-distinct-observation). |
| Which clues let a reader ask for fewer words? | [68.05% from 24 words versus 53.35%](evidence/GLIMPSE.md), [plan](GLIMPSE.md), [training](GLIMPSE-FIT.md), [live service](GLIMPSE-LIVE.md) and [equation](THEORY.md#770-reading-the-order-of-hints-through-a-differential-equation). |
| Can we prove the winning chapter at nearly the cost of a matrix product? | [949 proofs in 1.14 ms](evidence/CONE.md), [plan](CONE.md), [test](CONE-TEST.md) and [derivation](THEORY.md#767-comparing-two-normalized-responses-without-separately-bounding-their-lengths). A faster unchecked control took 0.91 ms. |
| Can a drawing miss a change between two correct answers? | [75 hidden changes of winner](evidence/BEND.md), [question](BEND.md), [controls](BEND-TEST.md) and [proof for a continuum](THEORY.md#755-a-certificate-for-every-setting-of-one-control). Adaptive refinement certified 99.918% of the range. |
| Can we change the attention of a chapter without its original vectors? | [The answer for 949 requests](evidence/ORIENT.md), [design](ORIENT.md) and [proof](THEORY.md#749-what-a-finite-set-of-directions-says-about-a-continuum-of-requests). All choices matched the numerical reference, with 937 certifications. Sharpening attention past the fitted setting lost accuracy. |
| Can we anticipate what a reader will remember? | [The result and the check against a simpler writer](evidence/VOICE.md), [task](VOICE.md), [choice](VOICE-MENU.md) and [derivation](THEORY.md#745-how-a-change-in-attention-moves-a-chapters-direction). The direct alternative identified 53.71% of chapters. The main method reached 45.44%. |
| Does the value of an excerpt depend on what the reader already saw? | [Training and test results](evidence/DISTINCTION.md), [plan](DISTINCTION.md), [rule](DISTINCTION-MENU.md) and [derivation](THEORY.md#743-the-cost-of-attracting-another-chapters-reader). Ordered overlap improved by 0.32 points. Identification gained 4.85 points at 64 words and lost 5.58 at 256. |
| Can we price every passage change without repeating all the comparisons? | [57,950 exact labels](evidence/SPLICE.md), [controls](SPLICE.md) and [proof](THEORY.md#744-when-does-it-pay-to-keep-both-sides-of-an-ordered-reading). Sharing both sides of each match took 15.12 ms instead of 33.25 for the faster matched alternative. |
| Can a summary keep its central account and distinctive clues? | [What survived in 467 chapters](evidence/EMPHASIS.md), [proof of retention](THEORY.md#715-what-a-retention-promise-implies-about-word-overlap) and [design](EMPHASIS.md) |
| Which clues help a reader tell two chapters apart? | [467 chapters and 949 descriptions](evidence/PORTRAIT.md), [plan](PORTRAIT.md), [pairwise overlap](THEORY.md#711-distinguishing-two-chapters-by-exposed-terms) |
| How much of a very large field must we evaluate? | [68.7 billion sites checked](evidence/STRIDE.md), [solving at the minimum input count](THEORY.md#708-the-least-possible-number-of-observations), [the path energy](FEATHER.md) |
| When does the first guess get in the way? | [Second opinion](evidence/RESCUE.md), [plan](RESCUE.md), [changing beliefs](THEORY.md#699-how-to-turn-off-the-first-locators-influence) |
| Can learned ranks buy fewer reads? | [One-read results](evidence/SCOUT.md), [plan](SCOUT.md), [3,708 choices](THEORY.md#698-when-additional-features-strengthen-the-fixed-comparison) |
| Can different words point to the same part of a paragraph? | [Matching the words of a question](evidence/GATHER.md), [training](GATHER.md), [field](GATHER-FIELD.md), [gradient](THEORY.md#696-a-gradient-for-evidence-from-other-words) |
| Does the benefit of a shorter excerpt survive searching for the answer first? | [One read, 225 fixed alternatives and eight adaptive comparisons](evidence/IRIS.md), [plan](IRIS.md), [accounting](THEORY.md#695-isolating-the-value-of-resolution-at-one-predicted-source) |
| How much context can we take away from an answer? | [The cost of cutting a paragraph](evidence/MARGIN.md), [plan](MARGIN.md), [solution](THEORY.md#693-calculating-support-for-any-cut-with-two-boundary-fields) |
| Can we settle a near tie without recalculating the entire answer? | [One-unit stress and the real cost of local repair](evidence/DUEL.md), [plan](DUEL.md), [proof](THEORY.md#692-recovering-a-close-decision-from-small-neighborhoods) |
| Can we choose an answer with fewer numbers and prove it? | [3,065 decisions at six coordinates and the one-unit stress test](evidence/DICE.md), [plan](DICE.md), [integer convention](DICE-NUMERIC.md), [proof](THEORY.md#689-a-low-rank-solution-and-a-stopping-certificate) |
| How much do possible quotations agree with one another? | [The three-temperature comparison](evidence/HALO.md), [plan](HALO.md), [source and wording](HALO-ERRORS.md), [derivation](THEORY.md#686-probability-and-overlap-on-intervals) |
| How much survives the strongest fixed alternatives? | [1,908 fixed settings](evidence/YARDSTICK.md), [plan](YARDSTICK.md), [exact costs](THEORY.md#685-giving-a-fixed-reader-every-proposed-starting-order) and [verification](REPRODUCE.md#hk-enlarge-the-fixed-comparison) |
| Can we change the purchase order as answers arrive? | [The cost of displacing a correct answer](evidence/OVERTAKE.md), [plan](OVERTAKE.md), [derivation](THEORY.md#683-the-value-of-an-answer-that-has-to-win) and [rebuild](REPRODUCE.md#hj-ask-if-a-new-reply-could-win) |
| Do the words near an answer tell us whether to trust it? | [Question-word fields and fixed windows](evidence/NEARBY.md), [plan](NEARBY.md), [formula](THEORY.md#682-the-value-of-two-flows-at-a-proposed-quotation) and [rebuild](REPRODUCE.md#hi-estimate-what-a-new-quotation-could-repair) |
| Is it more valuable to know when to start or when to stop? | [The cost with either decision perfect](evidence/LEVER.md), [plan](LEVER.md), [proof](THEORY.md#681-the-separate-values-of-knowing-when-to-begin-and-when-to-stop) and [verification](REPRODUCE.md#hh-separate-the-value-of-two-decisions) |
| Could finer prices reach one paid read? | [Exact minimum over the entire price range](evidence/SWEEP.md), [plan](SWEEP.md), [proof](THEORY.md#679-eliminating-the-price-grid-from-a-lower-bound) and [verification](REPRODUCE.md#hg-test-all-opening-and-continuation-prices) |
| Can we price the opening and final choice separately? | [1.452 reads on a secondary comparison and a stronger fixed alternative](evidence/TILT.md), [plan](TILT.md), [price grid](THEORY.md#678-a-monotone-final-bonus-and-a-three-dimensional-price-calculation) |
| Does the stopping rule deliver a better quotation? | [43,570 questions and 54 fixed choices](evidence/VERDICT.md), [plan](VERDICT.md), [prices](THEORY.md#676-lower-and-upper-break-even-prices-for-the-final-answer) |
| What if a new observation discredits a good answer? | [One threshold and 6,144 price witnesses](evidence/SEPARATOR.md), [plan](SEPARATOR.md) and [proof](SEPARATOR-PROOF.md) |
| When can we prove that no future observations are worth buying? | [3,072 exact cases and a four-million-address calculation](evidence/CEILING.md), [model](CEILING.md) and [proofs](CEILING-PROOF.md) |
| Does the same reading price work on adversarial questions? | [Two transfer results](evidence/CROSSING.md), [plan](CROSSING.md), [cost analysis](CROSSING-COST.md) and [two exact fixed costs](output/crossing-fixed.json) |
| Can we protect the last answer when later reads are free? | [The price of the remaining loss](evidence/RESERVE.md), [plan](RESERVE.md) and [proof](THEORY.md#671-a-balance-law-for-the-recoverable-deficit) |
| Can we learn the value of continuing directly? | [The price of the next passage](evidence/SNELL.md), [plan](SNELL.md), [the conditional proof](THEORY.md#668-learning-the-value-of-the-next-passage-when-outcomes-can-deteriorate) and [an alternative equation](RESERVE.md) |
| How does the probability change after each paid observation? | [The remaining evidence](evidence/FUSION.md), [plan](FUSION.md) and [proofs](THEORY.md#665-what-one-local-probability-identifies-about-the-next-purchase) |
| Is there a continuous model we can solve exactly? | [The first clock to ring](evidence/CHIME.md), [plan](CHIME.md), [calculation](THEORY.md#663-an-exact-continuous-decision-field-with-finitely-many-slopes) and [remaining probability](FUSION.md) |
| Does a finer decision field actually change what we read? | [Resolution from two to 4,096 intervals](evidence/PRISM.md), [plan](PRISM.md), [why the strategy has an error bound](THEORY.md#661-a-bound-on-the-gap-between-the-executable-and-upper-solutions) and [a continuous alternative](CHIME.md) |
| Is it worth searching all possible sequences? | [Exact ordering versus just choosing when to stop](evidence/TRAIL.md), [plan](TRAIL.md), [proof](THEORY.md#654-a-scalar-information-state-for-any-sequence-of-paid-observations) and [varying numerical resolution](PRISM.md) |
| What can we learn from just one paid answer? | [One score bit, five bins or fifteen combinations](evidence/LANTERN.md), [design](LANTERN.md) and [the information value proof](THEORY.md#651-what-can-one-initial-read-tell-us-about-the-rest) |
| Could another answer displace the correct source? | [One extra probability for seven competing passages](evidence/CANOPY.md), [the plan](CANOPY.md) and [the proof](THEORY.md#648-a-rival-that-can-displace-the-true-source) |
| Can we forecast the answer before the last layer? | [Training and calibration on 118 stories](evidence/VELOCITY.md) and [the first device check](results/velocity_on_device.csv) |
| Can a short read recover context outside its window? | [Training, comparison with averages and an answer ceiling](evidence/OUTSIDE.md) · [Buying the next full inspection](evidence/RECHECK.md) |
| Can we forecast the effect of one more passage? | [7,424 fresh model responses](evidence/CUBE.md), [interactive comparisons](output/Vectorai-Passages.html) and [why moving a sample can beat a finer grid](evidence/PROBES.md) |
| Can we recognize an improvement? | [Holding out each book reduced searches with a decline from 643 to 248](evidence/JURY.md) |
| Should we buy the next reply? | [Search used 5.54 instead of 14.48 generated seconds. With known passages one wide answer was better](evidence/SURPLUS.md) |
| Can the answer keep improving as we zoom? | [The exact cost of a replacement](evidence/DAMAGE.md) and [when the next model call cannot change the answer](evidence/PAUSE.md) |
| How to zoom on a claim | [Linked excerpts in novels](evidence/SCROLL.md), [sharing a word allowance](evidence/ELASTIC.md) and [preserving the first quotation](evidence/RETAIN.md) |
| How large can the field get? | [One million positions and half a trillion intervals](evidence/CENSUS.md) · [A local rule](evidence/CHORD.md) · [A general search with a fixed forecast](evidence/CROWN.md) |
| Can the reader estimate how many quotations to return? | [71.45 exact F1 on expanded public validation](evidence/TALLY.md) and [the price of stopping at an earlier layer](evidence/RUNGS.md) |
| Can we price repeated quotations without reading every word again? | [An exact quadratic calculation and a cheaper test for three views](evidence/RELAY.md) |
| Can a smaller model retain the answers and halve the time? | [Transferring choices under hypothetical counts](evidence/PUPIL.md), [three live passes through 18 policies](evidence/CLERK.md) and [the same readers after optimization](evidence/RELAY.md#what-happened-when-we-ran-the-full-service) |
| Can a complete smaller reader improve the first decision? | [70.23 F1 at half the arithmetic, versus 68.65 for the best fixed mixture](evidence/GRAFT.md) |
| Who needs a second opinion? | [The easiest list questions and the most valuable ones](evidence/REFERRAL.md) and [the effect of tied priorities](REFERRAL-TIES.md) |
| Does the second opinion improve the answer? | [Integrating every display price and checking the cost of withdrawing a name](evidence/REVISION.md) |
| Can a closer look remove an earlier answer? | [Stable names in a list](evidence/ENUMERATION.md), [compiling a published reader](evidence/DIAGONAL.md) and [pricing a quotation in one pass](evidence/LATCH.md) |
| How far does numerical resolution go? | [A million price estimates](evidence/SHORE.md), [changing the question's directions](evidence/FANS.md) and [interactions missed by one zoom control](evidence/PROBES.md) |
| Can a mathematically irrelevant change help a deployed model? | [Six extra coordinates and a failed exact match](evidence/GAUGE.md) and [the transfer to 1,406 arguments](evidence/ARGUMENT.md) |
| What if different sources serve different roles? | [The 16-state assignment field](evidence/ROLES.md), [transferring predictions](evidence/INFLUENCE.md) and [buying beyond the first 64 passages](evidence/SCATTER.md) |
| Can earlier questions teach a book what the reader wants? | [Online subject inference and a limit on identifying the right passages](evidence/SUBJECTS.md) |
| Does semantic zoom help actual answers? | [9,830 measured calls on 1,366 reserved questions](evidence/FINISH.md) including a sentence compressor, exact finite verification and adaptive purchases |
| What can be reused after a question changes | [A change of meaning](evidence/INTENT.md), [when an answer is missing](evidence/ABSENCE.md), [what six layers can learn](evidence/HALF.md) and [what happens when one sentence is removed](evidence/OCCLUSION.md) |
| Whether cheaper computation holds up against alternatives | [End-to-end search](evidence/SURVEY.md), [a direct integration comparison](evidence/HARMONIC.md) and [the effect on citations](evidence/CONTEXT.md) |
| How to put a manuscript in the reader | [Local guide](CATALOG.md), [source-only writer results](evidence/PORTABLE.md) and [installation](REPRODUCE.md) |

The studies below trace the original experiments. [The current assessment](DECISION.md) includes the larger follow-ups and the strongest controls tested since.

## Decisions

| Ultimate goal | Best evidence here | What still blocks the claim |
|---|---|---|
| **Semantic zoom** | The same ordered record can expose progressively more evidence without dropping earlier spans. [All 25,847 states](results/record_test.csv) in a 908-document audit matched their source. A learned 64-term chapter index achieved [87.11% vs 73.29%](results/address_test.csv) for TF-IDF at the same cap. | The chapter test uses human synopses as queries. A useful search key need not be a good summary. More detail sometimes lowers relevance. Strong independent summaries still win on some budgets. |
| **Drastically cheaper repeated inference** | [10,000 fresh questions](results/live.csv) took 157.82 s with a conditional reader and 388.15 s with eight full checks, including the write. A separate [multi-hop service](results/guard_live.csv) was 7.73× faster than a released two-hop retriever on 384 fresh requests. | The original speed target is 2× against the **cheapest competitive** reader. The first experiment's gain shrinks to 1.07× with tuned exits at the one-point quality tolerance. The multi-hop comparison shrinks to 1.37× against a small learned gate. |
| **Adaptive computation** | On [7,405 two-hop questions](results/duet_train_test.csv), an adaptive pair scorer matched its own exhaustive decision and reached 97.66% exact evidence retrieval. It beat the [best mixture of tested static budgets](results/duet_test_static_difference.csv) by 0.71 percentage points at its estimated cost. | It recovered only 45 of 88 difficult pairs versus 51 for the original reader. Protecting those cases costs more. A token-price comparison, a timer, and safety for a future question are different tests. |

**Recommendation.** Keep a reversible source, a learned index of where to look, and a separate order for what to show. Use a fast proposal followed by expensive checks only when a plausible alternative can still win. Retain the differential equation when it gives an exact reveal order, an error bound or a cheaper computation. The experiments have not established an advantage for painting an ever denser field with an image generator.

These are scoped results on disclosed workloads. An improvement over an internal version or one released baseline does not establish a new state of the art. Read the [comparison map](RESEARCH.md) before comparing scores across tasks. Paired 95% intervals below apply to the stated samples, without a family-wide adjustment for the many follow-ups. A difference compatible with zero is inconclusive.

## Try three levels of the same exchange

From this directory a recent Python 3 interpreter can read the included demonstrations without model packages, internet access or the original embeddings.

```sh
python3 -S -m src.semantic open output/tea.vzf --words 21 39 119
python3 -S -m src.record open output/route.vzt --level highlights
python3 -S -m src.record open output/route.vzt --level sentences
python3 -S -m src.atlas toc output/alice-planned.vza
python3 -S -m src.atlas open output/alice-planned.vza --book-words 256 --chapter 7 --words 64 --protect 64
```

The [tea-table field](output/tea.json) is bound to one quotation search over two novels. The [evening library trial](examples/route.txt) is a short test of exceptions. The complete *Alice* archive lets a reader change chapters and retain earlier sentences. *Alice* is a demonstration title seen by the book writer. These inexpensive calls change the view of a stored object. A new arbitrary question still requires retrieval and potentially a neural reader.

## 1 · What is actually encoded?

A book is a sequence of tokens, their source coordinates and the relationships needed to answer a declared class of questions. For literal recall, the book must distinguish any two editions with different recoverable words. An attention array alone can stay fixed while values or word identities change. A finite record and a larger rendering of it cannot distinguish these editions. [The earlier study](../bookfield/THEORY.md) gives the underlying information limits.

The writer here assigns source addresses to words, sentences, chapters and supporting spans. Depending on the task it learns either a proposal for a question, a prediction of which evidence belongs in a view, or both. The most direct test of the original attention idea extracts actual BGE query, key and value projections, pooled hidden states and local context. A reversible weighted graph propagates these features. A second model predicts credits for words and neighboring pairs. The reader can discard the original attention activations once it has compiled a view order. We test every important step against using the same information directly.

### A field whose threshold has a semantic meaning

Let a set of addresses $A$ earn predicted reward $F(A)$, with positive word costs $c_i$. A completed quotation, argument or linked phrase $H$ may earn nonnegative credit $w_H$ only when **every** required part is present. Use signed rewards $b_i$ for single addresses. At detail price $p$, choose the highest reward after subtracting $p$ for each word.

$$
F(A)=\sum_{H\subseteq A} w_H+\sum_{i\in A} b_i,\qquad
\Phi(z)=\sum_H w_H\min_{i\in H}z_i+b^\top z .
$$

Write $D=\operatorname{diag}(c)$. The equilibrium $u$ of the following nonsmooth gradient flow is unique.

$$
D\dot z\in\partial^+\Phi(z)-Dz,\quad z(0)=0,\qquad
u=\arg\min_z\big\{\tfrac12 z^\top Dz-\Phi(z)\big\}.
$$

With consistent tie handling, the addresses with $u_i>p$ maximize $F(A)-p\sum_{i\in A}c_i$ **at every price**. Each address needs one release value. The solution follows $z(t)=(1-e^{-t})u$. One can solve for these release values directly. A numerical rendering estimates the same solution. The price, the computation budget and the numerical tolerance are three separate controls.

[Sections 38–41](THEORY.md) give the proof, specialized interval algorithm, residual certificate and a counterexample for hard word caps. This application uses classical [submodular optimization](https://arxiv.org/abs/1111.6453). A fixed cap can fall inside an indivisible block. An available prefix and its price upper bound then bracket the best possible reward. The guarantee concerns the chosen reward. Incorrect rewards can still expose misleading text.

[Sections 53–60](THEORY.md) add mandatory qualifiers, phrase retention, concave coverage at existing breakpoints, projection from book to chapter and protection of a later reading budget. A fixed price order works only under its stated structure. For example, four chapters each limited to 144 words cannot retain a 640-word book view drawn entirely from them. The book writer has to reserve room before releasing the wide view.

### Which source belongs to a question?

A different field handles competitive evidence. Start with a cheap log score $b_i$. Reading an address reveals a correction $\ell_i$ bounded above by zero. Under the simplex gradient flow $\dot p_i=p_i(\ell_i-\sum_jp_j\ell_j)$, probabilities are proportional to $\exp(b_i+t\ell_i)$. A verified candidate wins once its final score exceeds every unverified upper bound, subject to the same tie rule as exhaustive reading. An additional pair of cheap and expensive readers creates nested bounds. [Sections 28 and 42–52](THEORY.md) specify these cases.

The certificate identifies the result of that scorer within that candidate list. A missing chapter, a wrong learned prior and an unsupported answer remain possible. A separate refusal mechanism can reject uncertain answers. It incurs false refusals as well as preventing some false answers.

## 2 · Semantic zoom across books and shorter documents

### A whole book, a chapter and a precise address

On 17 held-out BookSum volumes, the [portable archive](src/atlas.py) retained **1,757,945 words**, including a 350,187-word volume. All [2,904 checked views](results/atlas_distinct_test_books.csv) matched the writer, with exact source recovery. On this run the records occupied 5.21 MB, compared with 9.91 MB for UTF-8 and 3.78 MB for zlib alone. The extra space buys addresses and ordering. The fitted writer has another 1.18 MB of shared parameters.

- **Rereading.** Writing and packing took 12.58 s. Loading and indexing took about 0.49 s. Once loaded, 10,000 distinct requests for book and chapter views took [0.37–0.40 s](results/atlas_distinct_test_serve.csv). Those requests change a word budget or a chapter. They do not measure free-response inference.
- **Changing focus.** Project the book order into every chapter. The original book view can already contain more than a new chapter budget permits. Planning for three named transitions removed [all five overruns across 1,401 chapter switches](results/promise_supplied_test.csv), with a mean loss of 0.47 displayed book words. Other transitions can still overrun. A stronger promise for every possible region cost 56.78 book words on average. [Proof and trade-off](PROMISE.md).
- **Does a closer view help?** In 467 aligned chapters across 15 of those books, choosing the matching human description with an independent semantic encoder improved from [36.48% to 41.36% to 54.91%](results/story_test_matching_summary.csv) at 64, 144 and 256 words. From the first to last level, 168 improved and 50 worsened. Using full chapters reached 63.49%. A control without diffusion was competitive. [Chapter protocol](CHAPTER_RETRIEVAL.md).
- **Can the reader find the chapter first?** Reverse the direction. Given a human description, look up the chapter from its source terms. In 949 requests the [learned admission rule](ADDRESSES.md) at 64 terms reached 87.11%, a [13.82-point gain over TF-IDF](results/address_test_diff.csv) (95% interval 9.63 to 18.12), and 13.41 points over admission by the same BM25 scoring weights. Scores average within book first. About 11.16% of all entry counts survived. This is a count of term records, not a byte ratio. Full TF-IDF reached **89.55%**. With [only 24 query words](results/address_test_short.csv), the learned index reached 46.35%. Under the original learned rule retaining every term reduced the full-query score to 79.81%.
- **Can it locate a missing quotation?** In the harder [RELiC experiment](RELIC.md) the [trained reranker](results/critical_gap_test.csv) selected the complete quotation on 26.71% of 292 held-out requests, at both eight and 32 candidates. The right quote was available in 56.85% of the 32-candidate sets. Ranking is a bottleneck even when representation is sufficient. The [saved responses](results/relic_responses.csv) of long-context generative systems can win on partial overlap and lose on complete coverage. Different output lengths prevent a direct efficiency claim.

An additional [live quotation search](results/word_live_hold.csv) used 51 novels with no title hint, 10,000 queries, and a pooled mean budget of 585 words. It is a stress test on training titles, separate from the 292 held-out requests. The price field covered the whole quote in **43.43%** of requests versus 42.84% for the strongest direct membership rule. The [paired difference](results/word_live_hold_diff.csv) was 0.59 points (0.40 to 0.78 by book). The field connected evidence in **5.03 vs 10.29** fragments. Both retained earlier evidence. Their times, 49.70 and 50.24 s, were indistinguishable. Some requests consumed more than 585 words.

### A short excerpt may erase the exception

The [Multi-LexSum panel](ACCOUNTS.md) begins with a long expert account, not the underlying court filings. It holds out 908 cases. Expert one-sentence summaries exist for 312 and short accounts for 616, with 312 providing both. Caps are 48 and 144 whitespace words. Report ROUGE-L F1 on each available set and average the two scores equally. No claim is made that these excerpts are legal analyses.

1. **Quantify what is impossible.** [Exact reference-dependent optimization](results/accounts_test_oracle.csv) over all ordered subsets of complete sentences yields 43.12 points across the paired levels when each can start over. The best nested pair reaches 41.98. This 1.14-point gap is unavoidable within that family even with access to the correct answers. Shorter phrases enlarge the set of possible outputs.
2. **Control for the equation.** [Word and phrase selection](results/phrase_test.csv) with BGE features and graph propagation reached 33.20 vs 31.59 using local inputs. The same attention features without propagation reached **33.26**. The [difference from direct evaluation](results/phrase_test_diff.csv) was −0.06 points (−0.41 to +0.27). Shuffled links and a single propagation step did just as well. The value comes primarily from better features and choice of evidence.
3. **Protect meaning where it can be specified.** In 388 of 616 longer views, a retained sentence lost a word from a specified [20-word list](SCOPE.md) of negations, uncertainty and qualifications. Adding obligations prevented all such omissions. A model could meet this rule by avoiding hard sentences. The [phrase retention rule](CORE.md) also attempts to keep one named phrase of up to three words per originally selected sentence. It kept *every* named phrase in 306 of 312 highlights and 609 of 616 longer excerpts, with zero cue omissions and [32.57 points](results/core_test.csv). A list cannot prove that a qualification still refers to the correct person or event.
4. **Compare with a real generator.** A [released PEGASUS model](GENERATORS.md) generated the one-sentence account from the same long input. It scored [25.83](results/released_tiny.csv) vs 21.41 for the protected excerpts. A short abstractive summary can be better than a perfectly located fragment. It also needs a mechanism to verify its claims.

### Scientific papers

On [1,536 papers](results/outline_all.csv) from two additional panels, strict nested extracts reached 28.96 ROUGE-L points across three levels versus 26.58 for the earlier strict writer. Most of the gain came from matching list-style references. The strongest independent views reached 29.36. Strict retention costs [0.40 points](results/outline_all_diff.csv) (0.26 to 0.56) and avoids deleting evidence. A display that can fold material into a visible history used **191.60 vs 234.90** distinct words, removed **14.53 vs 60.44** words from active display and scored 29.30 vs 29.35. This mode preserves access through the history, not every word on screen.

A [new test on another 1,274 papers](results/article_all_diff.csv) isolated the marginal value of a reversible sentence field. Its strict score was 28.68, about 0.22 points above the previous writer, but 0.02 behind the matched local model. [Shuffling edges and removing propagation](REFRACTION.md) did not resolve this tie. Shortcuts in reference creation and imperfect summary metrics limit what these gains say about understanding.

## 3 · Repeated inference and adaptive depth

### Search the collection before reading paragraphs

Pool 2,067 SQuAD development paragraphs and hide the source of each question. Search across all titles for each of 10,570 requests. An answer is a contiguous span with a source address. Report normalized token F1, retrieval of the annotated paragraph, and F1 multiplied by correct paragraph identification. The last metric prevents an answer such as “1945” in another article from receiving full credit. This is a local open-collection evaluation. The original task supplies the paragraph.

| Policy, 10,570 questions | F1 | Right paragraph | Paragraphs read in full | Right paragraph on 288 late cases |
|---|---:|---:|---:|---:|
| Eight reads in original order | 83.44 | 88.23% | 8.00 | 52.43% |
| Learned location, then bounded verification | **84.68** | **90.31%** | 1.46 | **59.72%** |
| Cheap answer can compete with verified answers | 84.63 | 90.28% | 1.39 | 58.68% |
| Direct exit using the same location features | 84.14 | 89.77% | 1.16 | 54.17% |
| Allow a cheaper mixed exit | 84.16 | 89.78% | 1.12 | 55.90% |

[Matched replay](results/competition_main_test.csv) · [Paired uncertainty](results/reorder_main_test_diff.csv) · [Static competitors](results/frontier_main_test_hull.csv) · [Out-of-domain controls](SHIFT.md). The learned location head inspects all eight compressed address records. “Full reads” counts only expensive question-passage evaluations. Working on better proposals improves accuracy. The near tie between the last two rows shows why the incremental value of the flow needs its own control. The joint rule agrees with its own exhaustive score on every test item. That agreement need not transfer to the eight-read baseline, which uses another score.

### Charge setup, use distinct questions and then change the control

The [first service run](SERVICE.md) charged 9.58 s for indexing and reload. The same 10,000 different question strings went through real retrieval, tokenization, conditional reading and answer extraction for each policy. The [full results](results/live.csv) and [time intervals](results/live_time.csv) include these costs. Shared model training and downloads are separate.

| Comparison, same run | Total seconds | Ratio | Interpretation |
|---|---:|---:|---|
| Balanced vs eight fixed reads | 202.32 vs 388.15 | 1.92× | Primary bounded rule misses 2× |
| Tuned two-sided rule vs eight fixed reads | 157.82 vs 388.15 | 2.46× | Answer F1 83.45 vs 83.43 and source 88.68% vs 88.29% |
| Same rule vs a hard-case protection rule | 157.82 vs 231.50 | 1.47× | The faster rule can miss late evidence |
| One-point tolerance vs tuned direct exit | 130.89 vs 139.56 | **1.07×** | F1 82.88 vs 82.62, source 88.05% vs 87.50% |

An exact floor on sample means can be brittle. The protective rule misses the original F1 floor by **0.0033 points**. The rule taking 157.82 s clears that point floor, yet its [paired F1 difference](results/live_quality.csv) against eight reads is +0.016 points with interval −0.272 to +0.317. This experiment alone cannot establish equal population performance. The [later comparison](LENS_SERVICE.md) gives direct exits the new location head as well.

The original index cost 1.97 MB versus 1.60 MB of input and 0.91 MB for the text compressed with zstd. The [independent DensePhrases experiment](results/precision_confirm.csv) reduced a **different** 522.65 MB phrase array to 87.85 MB on 8,522 held-out questions, with 78.26 vs 78.33 F1. The 5.95× gain concerns that array only. Shared models can be much larger than either text or index.

### Two related pieces of evidence

Use HotpotQA distractor development requests with the supplied pool of candidate documents. Recover **both** supporting titles. No answer string is generated. The [released Beam Retrieval checkpoint](BEAM.md) reproduced 97.50% exact retrieval on 7,405 requests, close to the [published 97.52% in Table 3](https://aclanthology.org/2024.naacl-long.96.pdf#page=7). This is a particularly demanding quality baseline.

- A [bounded two-reader score](TWO_READERS.md) combines a lexical proposal, a trained small model and a full model in either document order. Outside the proposal list it can delegate search. It got **7,232 vs 7,220** pairs correct (difference +0.16 points, −0.04 to +0.38). The average cost is 498 large-reader tokens and 303 small-reader tokens versus 5,397 large tokens. Pricing small tokens at 8% gives [10.33× less estimated work](results/duet_train_test.csv). The benefit of adaptivity over a reoptimized mixture of tested static readers is [0.71 points](results/duet_test_static_difference.csv) (0.39 to 0.96) at that price.
- The [live second block](results/guard_live.csv) measured **55.52 vs 429.30 s**, including loads, for 384 fresh, preselected requests. It answered 379 vs 377 pairs correctly. [Paired timing](results/guard_live_diff.csv) gives **7.73×** (6.47 to 9.30) vs the released reader and **1.37×** (1.19 to 1.61) vs the small-model gate. A different [first block](results/beam_live.csv) had already shown how a simpler gate can beat a verification policy.
- **Regressions matter.** For the 88 cases outside the proposal list, the fast adaptive policy dropped to 45 correct vs 51. A [targeted protection rule](ROUTING.md) preserved all 51 earlier off-list successes, reached [53 on that slice and 7,229 overall](results/routing_test.csv), and retained a 5.71× work ratio against Beam. This is an exploratory replay after seeing failures. The protection proof is relative to the reference decision.
- **Transfer.** On [1,252 MuSiQue two-hop requests](results/musique.csv), the same frozen HotpotQA policy got 734 correct vs 643 with the transferred Beam reader. The [paired difference](results/musique_diff.csv) was +7.27 points (5.35 to 9.19). An inexpensive fixed four-proposal method got **733**, but recovered none of 348 off-list pairs. The adaptive reader recovered 101. The targeted protection rule kept all 96 earlier off-list successes at a smaller estimated speed benefit. No comparison to an in-domain MuSiQue-trained record is implied.

### Cost of a correct answer versus the cost of a proof

A large margin can eliminate nearly all later checks. If every query still requires one expensive call, the saving has a hard floor. [Section 37](THEORY.md) quantifies it. A better architecture must either answer many requests safely before that first call, reduce its cost with a smaller model or share computation among distinct requests. A faster solver for the final ordering alone cannot remove that floor. A valid certificate can save work even when its scoring rule is a poor predictor of truth.

## 4 · Which breakthroughs would change the result?

The detailed [research plan and comparison with current methods](RESEARCH.md) separates three priorities.

| Priority | Intervention and decisive test | Present status |
|---|---|---|
| **1. Scientific** | Learn a utility for retaining roles, qualifications and evidence together. Prove a single family of nested optima. Test even against a reader that can restart at each scale. | Exact for complementary evidence under prices. Hard limits, factual equivalence and reference-dependent quality require separate tests. |
| **2. Architectural** | Separate exact text, task-specific addresses, progressive views and a conditional verifier. Give direct readers access to the same learned coefficients. | Useful improvements in addressing, coherence and adaptive depth. Much of the gain survives removal of graph propagation. |
| **3. Engineering** | Solve on sparse events or on the short question, retain residual certificates, quantize only measured bottlenecks, then run a complete service under load. | Large kernel gains in sparse settings. Strong specialized direct algorithms often match them. Real service timings are substantially smaller gains. |

Three scale experiments illustrate the distinction.

1. [Field resolution](results/field_resolution.csv) tests interpolation of 58,895 coordinates, including decisions deliberately close to a threshold. Extra nodes reduce numerical errors. They cannot restore a distinction the writer removed. [Prior book work](../bookfield/results/stress.csv) evaluated 2.51 billion velocities without improving the 33/72 top-three retrieval result.
2. [Sparse propagation](results/wave_scale.csv) handles a synthetic axis of 100 million positions with 100,000 impulses. Skipping gaps is hundreds of times faster than a dense sweep, yet a direct sparse radius rule is just as fast. At high density that advantage disappears. A [10,000-query retrieval test](results/indexed_10k.csv) on 51 books showed about 2.23× vs dense including setup, with no advantage over the best sparse control.
3. [The question-sized solve](QUESTION_FIELD.md) reduces a reversible diffusion on $n$ passage tokens to a small system on $m$ question tokens. For $n=2048,m=16$ the [CPU calculation](results/question_scale.csv) took about 0.17 ms versus 44 ms for the full linear solve. One propagation step was faster again. The exact reduction does not guarantee better answers. [Matched learned readers](results/competition_qflow_test.csv) test that separate question.

## Evidence map

- **Foundations.** [Protocol](PROTOCOL.md), [dated follow-ups](FOLLOWUP.md), [prior art](RESEARCH.md), [proofs](THEORY.md), [scope of changes](CLARIFICATIONS.md). Local SHA-256 files establish content identity, not an external timestamp or a guarantee against selection effects.
- **Books.** [Novel search](NOVEL.md), [quote alignment](RELIC.md), [sentence spacing](SPACING.md), [evidence prices](LEVELS.md), [story order](STORY.md), [focus changes](ORDER.md), [protected limits](PROMISE.md), [search keys](ADDRESSES.md), [consistency](CONSISTENCY.md).
- **Reading.** [Overview](OVERVIEW.md), [independent paths](PATHS.md), [structured articles](READING.md), [propagation controls](REFRACTION.md), [expert accounts](ACCOUNTS.md), [phrase selection](PHRASE_ZOOM.md), [exceptions](SCOPE.md), [phrase preservation](CORE.md).
- **Retrieval and systems.** [Fixed and adaptive exits](STOPPING.md), [evidence bundles](BUNDLES.md), [off-domain transfer](SHIFT.md), [abstention](REFUSAL.md), [token locations](APERTURE.md), [competing answers](JOINT_ANSWER.md), [two-reader verification](TWO_READERS.md), [transfer to MuSiQue](CROSS_DOMAIN.md), [live service](LENS_SERVICE.md).
- **Reproduction.** [Commands and environments](REPRODUCE.md), [source pointers](sources.json), [small demonstrations](output/), [measurements](results/), [algorithms](src/), [test suite](tests/).

A deployment would still need source access controls, model and tokenizer versioning, a refresh strategy for changed books, language-specific boundary tests, user studies of interpretation and an end-to-end benchmark including any final generated response. An exact span and a low-cost lookup are valuable intermediate results, not full guarantees of comprehension.
