# Vectorai results since the first timed book experiments

**19 December 2026 · Berlin** · [Decision review](../REVIEW.md) · [Illustrated review](output/pdf/Vectorai-Review.pdf) · [How the work diverged](evidence/HISTORY-TRACE.md) · [Acceptance tests](GOALS-UPDATE.md) · [Research gaps](GAPS.md) · [Detailed record](STATUS.md) · [Short report](output/pdf/Vectorai-Checkpoint.pdf)

**The earlier recap stopped before the shortened reader, its actual timing and the new book tests.** [The last of the 17 linked results](evidence/HEMLOCK.md) timed a reader at 4.16 seconds for 1,024 questions, versus 6.95 for full reading. Each question came with the marked passage and a rival. Since then we have tested where evidence appears as a book comes into view, whether an answer survives a change of meaning, and what the measurement grid itself can hide.

**The main scientific decision has changed.** In [the four-book transfer](evidence/RESPONSE-AUDIT.md) the original 184 compact rankings reached at most 14 of 406 questions with an answer key. The [extended resolution limit](evidence/GRID-LIMIT.md) is **16 of 406**, including arbitrarily fine spatial grids within the numerical contract. A hidden-state mean in the same four-bit format got 231. Retire this passage score. Keep the question of what else the equation might represent separate from the useful evidence reader.

## The three scoreboards

| Goal | Best relevant observation | Decision |
|---|---|---|
| 1. Semantic zoom | On [60 books](evidence/ACACIA-BOOKS.md) the selected reader recovered 787, 1,137 and 1,298 of 1,800 complete phrases at 48, 112 and 224 words. Eligible controls reached 788, 1,157 and 1,302. [Keeping all sentences whole](evidence/SYCAMORE.md) gave 744, 1,127 and 1,277. The [first continuous windows](evidence/GUTEN.md) had 675, 957 and 1,126. | Still open. Require gains at **every** width over strong direct choices, reliable meaning and negation protection. |
| 2. Drastically cheaper repeated inference | [Three runs of 10,000 fresh questions](evidence/QUEUE-LIVE.md) took 166.98 seconds in total against 166.80 for the cheapest qualifying alternative. An [earlier direct policy](evidence/SERVICE-TRACE.md) took 264.91 s, giving 1.586× at one point of tolerance. [The later 1.67× result](evidence/HEMLOCK.md) measures the reader with supplied candidates. | Still open. Strict quality failed. At fixed per-request prices, greater reuse alone cannot raise 1.586× above 1.685×. |
| 3. Adaptive computation | [Fresh delivery on the familiar second queue](evidence/CASHEW.md) used 1,535 full reads for 2,048 questions. It beat the equal-work mixture by +3.71 F1 [2.63, 4.14]. The cheapest one-point mixture cost 2.0009× as many reads. | Partial. Only 86 of 10,000 article draws met all three conditions. Strict parity failed. [Clocked service](evidence/MACADAMIA-TIME.md) averaged 16.37 seconds, ahead of the four-limit fixed control at 20.72 but behind the two-limit control at 15.17. |

## 19 December, UTC

**Can we keep the early decisions and use a stronger reader for the rest?** [Replaying the published choices](evidence/PAIR-FALLBACK.md), one conservative setting kept all 7,204 correct pairs and gained seven more on HotpotQA. It used 2,820 of 7,384 full decisions but 7,261 small calls. A simpler score-gap rule achieved the same total with 3,075 and 3,982. Even the most aggressive of 50 settings could not halve full decisions on MuSiQue. This is counted work only.

**How did we compare to the authors' actual results?** The [released passage lists](evidence/PAIR-RELEASE.md) change the MuSiQue comparison from +8.71 over a local HotpotQA transfer to **−23.88** [−26.68, −21.09] on the same 1,252 questions. On HotpotQA we beat the released list by 27 pairs but had no clear lead over locally run width-two Beam. On 2Wiki the authors led by 73. The 13.02× time ratio holds for one timed port. The same-allowance gap control took only 1.075× as long.

**Was the useful grid larger than the ones tested?** [Every size from 2 to 256 and a bound on all finer grids](evidence/GRID-LIMIT.md) show that the best fixed record and generated field retrieves any marked paragraph in the first three on seven of 406 questions. If an expert could see the answer and change resolution per question, the best fixed record reaches 12. The limit of 16 requires freedom to choose among records and include the known velocity. The simpler reader gets 231 with no answer key.

**Why did the scientific reader beat Qwen by seven points?** The [same 96 papers](evidence/PAPER-TRACE.md) showed +7.08 ROUGE-L points for the solved reader and +7.02 after replacing the solve with one weighted update. At 112 words the difference versus Qwen was +49.40 for references that reused at least half their wording from the source and −0.93 for the rest. The mean gain on an independent similarity measure was +0.32 points [−1.05, +1.63]. Across the full 1,044 primary papers, the change from one weighted update to the solve moved 437 paths and scored −0.02 [−0.12, +0.09].

## 18 December, UTC

**What happens when competing readers can also link sources?** On [19 full novels](evidence/NOVEL-CONTROLS.md) 54.27% at 4,096 words compared with 54.51% using a different ranker on the same 512 passages and 55.25% with extra checks. The earlier advantage against any single continuous view remains. At 48, 112 and 224 words the original averaged 9.95% complete paragraph sets, versus 11.61% for the best other fixed policy. These comparisons reuse familiar titles.

**Can the model recover context from omitted words?** [Five new fits](evidence/LINDEN.md) trained on 37,273 questions. At quarter width on 1,024 held comparison pairs, distributing context by distance gave 86.91 F1 versus 86.81 without a new message. The strongest of 95 rivals within both arithmetic budgets reached 87.03. At half both budgets the best of 114 alternatives missed the strongest full readers by 2.11 points on the worse of answer and source accuracy. This measures a supplied-pair reader.

**What changed when the reader could see more of the edits?** [Re-reading the actual screens](evidence/JONQUIL.md) produced 447, 465 and 472 completely correct groups at 48, 112 and 224 words. Earlier scores with the same reader were 449, 450 and 472. Twelve new correct groups from newly visible evidence canceled twelve losses from newly hidden evidence on the shortest screen. With the entire passage visible, 720 of 1,107 required changes still got an unchanged verdict.

**Did the reader notice a change without acting on it?** [Among 720 missed reversals](evidence/EDELWEISS.md), the correct answer gained ground in 443 and lost ground in 270. Seven required an answer outside the choices. [A proof](THEORY.md#1007-when-a-shared-change-of-preference-cannot-repair-an-edit) rules out any shared additive preference fixing the latter 277 pairs. The strongest existing joint ensemble got both answers right on 285 of 1,107 changes. Its ideal preference ceiling was 831. [Eleven question groups](results/edelweiss_repeated.csv) also had a batch-width discrepancy.

**Can training separate a change of meaning from a preference for yes or no?** [A conditional loss](evidence/HIBISCUS.md) identified 834 of 1,107 relative changes, but only 286 pairs were fully right. It completed 533, 585 and 581 groups against 561, 609 and 608 for the strongest controls. The 112 and 224 leaders both used earlier observations.

**How was the new book reader chosen?** [Selection on 16 books](evidence/SYCAMORE-CHOICE.md) fixed a whole-sentence reader after training on 24 others. It recovered 182, 293 and 335 of 480 validation phrases versus 194, 297 and 338 for the best direct options. These are selection results. [Results for the other 60 books](evidence/SYCAMORE.md) are reported separately.

**What does earlier reading add?** [All 36 paired direct history models](evidence/BALSAM.md) beat their current-only refits at 224 words. Comparing the strongest in each family gave +1.07 points [0.10, 2.33] at that width only. The reader chosen on development never answered unknown at full width. It missed every one of the 157 supported scope changes involving that class.

**Can one threshold restore missing answers?** [Even with an answer key](evidence/CALENDULA.md), no global adjustment to unknown on the 72 tested models could match the 564-group leader at 48 words. On the selected history model, matching the development frequency restored 92 correct unknown answers at 224 words and displaced 135 correct binary answers. Two new direct policies reached 611 full groups at the longer levels.

**Could we protect correct binary answers when restoring unknowns?** [The selected rule](evidence/BEGONIA.md) restored 40 unknown answers but lost 75 correct yes/no decisions at 224 words. It completed just one of 157 required changes involving unknown. Two retrospective controls raised the longer-level marks to 615 and 614 of 2,057 groups. The leader at 48 remains 564.

**Can the model learn the internal boundaries of lists?** [Two matched training runs](evidence/OREGANO-FIT.md) favored the first checkpoint for both readers. On 37 usable list questions at selection the complete-answer loss fell from 4.669 for the direct reader to 3.300 for the structured reader. This is a development result.

**When is a change impossible to act on?** [The English reader pilot](evidence/LOBELIA-PILOT.md) counted 822 conflicting training pairs with identical inputs at 48 words, 51 at 112 and none at 224. This is a count of pairs among training variants. Held accuracy remains unmeasured. The new reader can use changed positions as supervision during training without needing another version at test time.

**What does it cost to audit the adaptive policy?** [The exact set of extra observations](evidence/PECAN.md) contained 191 responses beyond 1,535 on the second queue. Those covered all 10,000 resamples, 4,786 of which left the original path. All 251,342,898 scheduled steps across both queues and 16 settings matched a separate simulation under immutable replies.

**Did the 13 inconsistencies affect the negation result?** [All 74,104 score vectors](evidence/EDELWEISS-DEVICE.md) repeated exactly at fixed shapes. No test group changed correctness with the original readers at 48, 112 or 224 words. [Refitting](evidence/HIBISCUS-CANONICAL.md) kept all seven selections and changed counts from 533, 585 and 581 to 533, 586 and 582. All three deficits against the 938 original controls remained clear.

**Can the live reader work without precomputed answers?** [Two new builds](evidence/CASHEW-PILOT.md) reproduced the same 17 delivery decisions with 13 full reads and no hidden replies. Both independent decoders and the literal span probabilities matched. All opening priorities shifted relative to the earlier archive and the collection needed an extra 252.5 MB. No speed claim follows from this pilot.

**Where does the fixed competitor save work?** [Eight direct programs](evidence/MACADAMIA.md) matched the original article scores on both queues. The depth-two leader on queue two reached 86.77 answer F1 and 55.17 on late locator cases. One of the single-read mixture components could skip 1,953 of 2,048 compact predictions because the full answer always wins at the shared site.

**What changed at delivery?** [Training the list reader](evidence/OREGANO-ANSWER.md) improved F1 by +2.83 [1.78, 3.91] against its matched decoder. It issued 955 additional answers, including a net 248 more correct. It reached 37.07 against 41.74 for the best direct comparison. The first pointer fit at 48, 112 and 224 words on 1,257, 1,323 and 1,399 pages when correct, behind the strongest 1,354, 1,430 and 1,514. One of 198 required lists survived filtering.

**Did the adaptive results survive actual delivery?** [Rebuilt twice](evidence/CASHEW.md) from the unmarked 2,020 paragraphs, the one-location service reached 85.39 F1 on 2,048 questions. The equal-work mixture scored 81.67. Late-locator F1 gained 7.99 [1.52, 16.88] over shuffled priorities and lost 0.39 [−19.68, 15.92] against eight full reads. The 1,535-call and 1,504-call settings met both one-point quality and twofold read ratios on the observed queue. All strict settings missed. Only 86 of 10,000 resampled queues passed all three conditions for the primary.

**Can counting solve it?** [Even a perfect choice of count](evidence/JUTE.md) would cap correct pointers at 1,346, 1,419 and 1,503 at the three budgets, below the strongest observed direct scores. Granting the grader the source window too lifts the ceilings to 1,915, 2,001 and 2,116. This points to the need for better location comparisons. Separately, [17 direct services](evidence/MACADAMIA-PILOT.md) recovered all archived actions on 17 pilot inputs.

**Where does the source choice get lost?** [A union of six readers](evidence/KAPOK-BANK.md) could supply 2,568 exact answers. Keeping the second choice of the single-answer readers adds 164. On 902 questions every correct proposal repeats words at another proposed location. These are limits with reference access. Only 72 of 198 required lists have a correct proposal.

**Where does field resolution help?** [With eleven grid spacings](evidence/KAPOK-GRID.md), refining the step from 64 words to one makes 636 more correct short views possible. From 16 words to one the upper limits are only 21, 9 and 3 across the widths. Exact placement can be computed without generating every sampled screen.

**What reached the screen?** [A full display test](evidence/OREGANO-ZOOM.md) revealed 2,327, 2,582 and 2,805 complete answers on 7,830 questions. The longer screens beat the older matched controls. Adding 387 new matched controls raised the strongest direct counts to 2,344, 2,606 and 2,815. With the broader set of 2,046 direct alternatives the marks are 2,510, 2,710 and 2,874.

**Can a better equation for the display correct a poor prediction?** [KAPOK](evidence/KAPOK-PREDICTION.md) tested all 64 training configurations on identical inputs. The primary lost to the best of 382 direct rules at all widths. A direct categorical predictor with a separate verdict fallback raised the observed short-answer leader from 41.74 to 41.86 F1. [MORINGA](evidence/MORINGA-PILOT.md) used a mass-conserving differential equation to adjust where to spend words. On 128 unmarked fitting questions the mean upper bound on further predicted improvement fell from 0.02153 to 0.00180 out of three. The feasible score itself improved only 0.00222.

**Where does sentence protection prevent a correct answer?** [NUTMEG](evidence/NUTMEG.md) restored the original paragraph, list and table boundaries. Preserving the original cue sentences, contractions and extra hard exclusions while protecting all structurally segmented wider cues made 62, 46 and 29 more correct quotations possible with an answer key. A more permissive structural rule made 342, 276 and 147 possible but splits some earlier protected sentences. Neither changes the original acceptance test.

**Can the comparison account for the work?** [Rechecking 28 pilot records](evidence/MACADAMIA-FIXTURES.md) recovered all 786 replies and 1,501 full reads. The same audit covers the [31-service comparison](MACADAMIA-TIME.md). The old records supply test cases for the verifier only.

**Can the answer model also search?** [A new experiment](evidence/TAMARIND-READ.md) captured two summaries inside the frozen reader at five different depths. The 69,008 sequences include 102 truncated paragraphs and every repeated question. All 36 batches in an independent check reproduced exactly. These checks cover the inputs to [the search experiment](TAMARIND-SEARCH.md).

**Where does numerical accuracy stop helping?** [Moving from one sweep to 17](evidence/MORINGA-ZOOM.md) closed 90% of the mean upper gap on 7,830 questions. It added 6, 4 and 6 complete literal answers. No additional correct named answer was delivered. The strongest 1,459 matched methods led by 42, 67 and 44 complete answers across the three widths.

**Can the model find a question's source before reading it jointly?** [A sixth-layer operator with BM25](evidence/TAMARIND.md) put the correct source in the first eight on 9,029 of 9,498 questions. It beat BM25 by +1.78 points [1.12, 2.46] and trailed the strongest of 276 direct controls by 1.94 [1.45, 2.57]. Without BM25 this architecture failed the source-accuracy ceiling on the second queue.

**Could we just change the budget?** [Every possible stop](evidence/BAOBAB.md) on the second archived queue was tested in each paired draw. Even if the reader could see all grades before deciding, only 437 of 10,000 draws had a passing stop. The best common allowance managed 119. The next design must change the order or the replies.

**What changed at table and paragraph boundaries?** [Allowing conservative breaks](evidence/NUTMEG-ZOOM.md) added 54, 47 and 24 complete answers across 7,830 pages, all on the earlier overlapping questions. Direct placements with the same protection led by 20, 24 and 11. At 224 words the entire net gain over the older guard occurred alongside omissions of extended cues.

**Where did the 526 missing quotations go?** [Rechecking 3,000 book questions](evidence/YARROW.md) found 470 with the same contiguous alphanumeric tokens in the original passage, including 172 where only whitespace normalization was needed. At twenty passages the complete reader retrieved 2,414 literal hits. The ceiling is 2,474. The reader's clearest advantage is placing evidence first, +2.50 points [1.40, 2.90] over the best of 19 other rankings.

**Where do short views fail?** [Rechecking every prior placement in the answer-word study](evidence/YARROW-VIEWS.md) found 306, 248 and 159 eligible phrases missing from every proposal at the three widths. Another 159, 160 and 87 were available but missed by the selected reader. Nesting itself removed zero possible hits with the original cue protection. Requiring every sentence to stay whole produced a separate loss.

**Can training cover missing regions?** [Re-encoding every word of the first five retrieved passages](evidence/MIMOSA-INPUTS.md) preserved all positions across 27,845 windows. Of 720 fitting questions, 554 supply literal examples and another 124 supply token-aligned training signals. No known passage was added.

**Where should learning respond to a negation?** [Five reader fits](evidence/LOBELIA-FIT.md) gave the direction loss 370 complete group views out of 984 on development. The proposed location loss gave 363 and its displaced control gave 364. All first and selected checkpoint logits were reproduced.

**Can the answer reader now take over search?** [Competitive training](evidence/TAMARIND-RESIDUAL.md) found 9,009 sources in eight tries on 9,498 questions. Word search found 8,860, the matched direct fit 9,042 and the earlier retriever 9,213. Keep the stronger comparator.

**What does higher resolution buy mathematically?** [Every word in five passages](evidence/MIMOSA-INPUTS.md) gives 558,253,247 potential quotations across 1,800 evaluation questions, before protection or display. [An eight-word construction](THEORY.md#1026-which-interior-evidence-can-an-endpoint-model-reproduce) proves that a centered first moment can express scores that six other interval rules cannot. The same integral can be evaluated by direct prefix sums. Whether the distinction improves the reader is still an empirical question.

**Have the new models actually been fitted?** [All 16 interval models](evidence/MIMOSA-FIT.md) trained on 720 questions and reproduced all 48 saved parameter sets. The endpoint model with a length adjustment had the lowest final training loss in both groups. [A limit on the interpretation](THEORY.md#1027-when-should-nesting-improve-a-quotation) explains why nesting on its own cannot improve on an exact independent optimum at each width.

**Where did the extra exact answers come from?** [With 480 development questions](evidence/MIMOSA-CHOICE.md) the two transport readers each found 107 exact first choices when forced to pick. The extended reader declined fewer questions, but its log loss rose from 3.053 to 3.492. [Changing only the chance of no match](THEORY.md#1028-which-probability-changes-can-affect-a-quotation) cannot by itself improve the exact optimum of a single question's coverage.

**What changed on negation?** [The grouped English reader](evidence/LOBELIA.md) got 644, 722 and 732 groups entirely correct out of 2,057. The gains over the 2,259 earlier settings were +3.89, +5.20 and +5.74 percentage points. All three adjusted lower limits were positive. This was a direct control. A second direct reader reached 729 at 112 words. The proposed localization lost at all three widths and the grouped reader retained just 486 complete groups across all three screens.

**Where did extra resolution stop helping?** [On 480 development questions](evidence/MIMOSA-VIEWS.md), the primary sentence reader gained 3, 8 and 11 exact phrases by increasing the initial candidate count from 16 to 1,024. Integrating all 157 million intervals across those questions tied 1,024 at every width. The direct controls still led.

**Can a skipped word contribute once?** [A numerical pilot](evidence/HORNBEAM-PILOT.md) restored messages in one attention operation. The calculation agreed with an explicit reference within 0.000005 in single precision. In half precision even the hidden-message control changed confidence on 154 of 320 passage decisions, with no changed endpoints in that pilot.

**Can a direct reader reconstruct the signed areas?** [With the question and three views](evidence/PALMETTO-INPUTS.md) every one of the 253 interactions is a quadratic of a short history. That identity held across both panels to within $4\times10^{-15}$. We include a full history-product control.

**Where is the missing quotation?** Of 1,800 [book questions](evidence/MIMOSA-FORECAST.md), the model ranked 1,409 correct spans in its first 1,024, just 433 in first place if forced to answer. Only 14 of the 391 misses could be recovered by reordering the same candidates.

**Can the model track who changes first?** [Combining eleven streams](evidence/PALMETTO.md) raised group success on negation to 682, 801 and 806 of 2,057 at the three widths. The older maxima were 644, 729 and 732. Direct methods with the same observations reached 709, 823 and 835. Just 582 groups stayed wholly correct at every nonblank level for the proposed model.

**What if we restore a skipped word's message?** On [1,024 supplied pairs](evidence/HORNBEAM.md) the proposed correction scored 86.31 F1, the exact repair at that layer 86.62, and the same reader with no extra message 86.91. With preparation the primary cost 69.32% of full active computation and 79.65% with padding. These are operation counts.

**Can the comparison be repeated?** [Both orders of 31 services](evidence/MACADAMIA-REHEARSAL.md) returned the same sources, addresses, text and work counts on the 17-request pilot. The auditor checked all 1,054 delivered replies. The shared-device times are excluded from speed claims.

**Can a better probability model select worse text?** [Every one of 480 development questions](evidence/ACACIA-DECISION.md) had lower average squared error after enforcing which displays can contain the same phrase. The joint decoder went from 198, 296 and 330 complete quotes to 192, 298 and 333. It kept earlier words but fell short of the best direct totals of 198, 300 and 336. The six-model [input forecast](evidence/ACACIA-FORECAST.md) had only a small advantage over ridge regression.

**Where does more resolution help?** [On 60 books](evidence/MIMOSA-BOOKS.md), at 224 words, using 16, 1,024 and all candidate spans yielded 1,200, 1,270 and 1,271 complete quotes. The same three resolutions gave 693, 700 and 700 at 48 words. The primary nested choice dropped zero earlier positions. The 480 alternatives include higher counts at every width.

**Can the change be made safe for literal hits?** [A source test without the answer key](evidence/DOGWOOD.md) earned 198, 297 and 332 on the same development books. All previous hits survived at all budgets. Even using the marks, the same safety rule permitted only 0, 1 and 2 extra hits over the original in this menu. The direct leaders still reached 198, 300 and 336.

**Is the menu too small?** [Allowing any words in the whole book](evidence/IRONWOOD.md), a perfect selector retaining all starting positions could reach 198, 297 and 334 quotes. The smallest replacement allowance that permitted matching all direct counts on these 480 development questions was six words per draft view [6, 20]. No word may be taken away during actual expansion. These figures require the answer key.

**Can repeated text help?** [Allowing identical copies anywhere in the book](evidence/BANYAN.md) added no valid hit over preserving the original coordinates. The positions of required pieces alone ruled out 229 of the 232 remaining cases across development widths. All searches finished.

**What changed on the clock?** [All 31 services](evidence/MACADAMIA-TIME.md) repeated the same texts and addresses for 2,048 questions. With 1,535 full reads the adaptive policy gained 3.82 F1 [2.95, 4.79] against the delivery at the same fixed read count. It took 16.37 seconds to the matching fixed schedule’s 14.36. [Who qualifies](evidence/CAPER.md) matters. The cheapest fixed service with one point of tolerance on answer and source took 15.17. It failed on late locations. Requiring both hard groups too raised the cheapest fixed price to 20.72. An earlier voting service passed in 16.68, and a different adaptive allowance passed in 16.24. Across both quality definitions zero of 10,000 article resamples gave a qualifying twofold win against all competitors.

**Can we follow a word between two measurements of attention?** An [unmarked fitting pilot](evidence/HEATHER-PILOT.md) measured the frozen reader on the same passages followed by a question and a fixed neutral request. A mathematical path between them gave 98 interior maxima among 624 inspected coordinates. At 16 intervals the largest measured error in a peak was 0.000032. Whether these scores help choose support remains open.

**Where did the next quotation gain come from?** [On 60 books](evidence/SYCAMORE.md), observing up to six opening tokens instead of one improved average complete quotation recovery by 1.83 points [1.00, 2.70]. Also measuring stopping points gave −0.13 [−0.63, 0.39]. With all observations the selected field reached 744, 1,127 and 1,277 of 1,800, versus 784, 1,139 and 1,283 for direct readers. The 48-word winner allowed some partial sentences. The strongest direct whole-sentence readers still led at every width.

**Can we promise a better prediction?** [On 60 books](evidence/ACACIA-BOOKS.md) a certified correction guaranteed lower mean squared probability error on 1,799 of 1,800 questions. The same procedure with a secondary ridge forecast improved all 1,800. The selected policy changed 3,001 screens, but only 36 gained a quotation and 25 lost one. Its average difference against the strongest eligible controls was −0.46 [−1.11, −0.26] points.

**What if we protect the entire opening?** On [60 novels](evidence/PROTECTION-BOOKS.md), a whole-book selector with the answer key could add at most three and four complete phrases at the first two widths while keeping all original draft positions. Relocating repeated fragments gave no further gain. A [finer grid](evidence/HOLLY-BOOKS.md) certified 1,765 of 1,800 paths before extra measurements. With construction, two-word resolution took 8.555 seconds against 0.608 seconds for a direct sweep choosing the same words. The repeat took 5.305 versus 0.573 seconds. This is placement after shared inputs.

**How much of the result survives a fairer comparison?** [Rechecking 28 inputs](evidence/LINEAGE.md) gave the 28 nested competitors 787, 1,152 and 1,302 quotation hits. The primary tied at 48 and trailed at 112 and 224. With the 30,000 answers and observed times held fixed, the shared queue met the pooled one-point answer and source limits on 9,999 of 10,000 article resamples. None met those limits and halved time. These figures are retrospective.

**Is 66.70% on books a semantic zoom result?** The [public grader audit](evidence/GUTEN-AUDIT.md) reconstructed all 2,001 literal first hits on 3,000 questions, with only 14 of those passages fitting whole in 48 words. The [distance calculation](evidence/GUTEN-CONTROLS-INPUTS.md) exactly reconstructed both scores and locations in 4,323,000 regions. Removing it changed the selected regions for 2,997 questions.

**Can the original equation solve the wrong problem accurately?** [Rechecking both novels](../bookfield/ATTRIBUTION-RESULTS.md) showed that direct weighting found 43 marked passages, one nonlinear update 35, the equilibrium 33, and generation 33. All 72 sets agreed between generation at 33 nodes and the nonlinear equilibrium. Repeating the word fits in higher precision reversed the apparent advantage of training with a generated field.

**Where does fitting the derivative help?** [72 records](evidence/MATCHING.md) use the same coefficient budget. At ordinary strength the best derivative fit scored 4.55% error, versus 5.78% for the two newly adapted methods and 3.08% for a simpler local fit. At a 5% share of artificially amplified questions, derivatives led by 1.04 points. All three winning records located the right book just 77 times out of 406 using total attention mass.

**Did the book score simply favor one title?** The [exact answer-key calculation](evidence/TITLE-PAIR.md) lets a reader choose one bonus per book. Even the best such bonuses raise the original score from 77 to only 182 correct out of 406. The mean hidden-state control reached 360 without them.

**Could the trained model pick complete lists?** [The revised reader](evidence/LUPINE.md) achieved 36.05 F1 against 41.74 for the earlier leader. On 198 requests requiring several answer components it chose zero complete lists. [Changing only the component count](evidence/CHICORY.md) could at most recover 49 with these scores. Giving the grader both outer endpoints too raises the limit to 109.

**Is a longer single answer sufficient?** [Counting whole answer sets](evidence/MULBERRY.md) gives a ceiling of 2,809 answers that could be named and shown at 224 words with one component even with the key. The best direct screens showed 2,848. Six short components raise that ceiling to 2,935, leaving room for 86 errors to keep any lead.

**What prevents semantic zoom from winning?** [A controlled layout comparison](evidence/GINKGO.md) attributed −1.73 points at 48 words to additional sentence protection and −0.01 to retaining earlier words. At 224, retaining earlier words accounted for −1.61 points and protection for −1.02. Even if every possible direct hit survived, the wider policy needs 122, 85 and 46 new hits on other pages simply to move ahead.

**Could the adaptive policy actually run in batches?** [Scheduling only certain purchases](evidence/AMARANTH.md) reduced 1,535 single-call decisions to 15 and 13 dispatch rounds. All 56 recorded replays matched the ordered policy. These are counts of batches with the same full reads.

**How much preparation did the adaptive policy need?** [One compact prediction per model](evidence/CHERRY.md) preserved both queues’ one-point means at 1,535 reads. On the second queue that reduced the compact candidates from 16,384 to 2,048 and changed four delivered spans. The answer gain over the best fixed mixture was +3.71 F1 [2.63, 4.14]. Both the price and quality conditions held in 86 of 10,000 paired resamples.

**What happens when the competitors get cheaper?** [Repricing all fixed choices](evidence/SUNDEW.md) on 10,000 resamples of the second queue preserved a positive equal-work advantage in every draw at 1,535 calls. The four quality means passed in 3,284, the twofold price in 3,620 and both together in 80. The observed result is fragile.

**Did a choice from one queue halve the read count on another?** [A conventional confidence ranking](evidence/PANSY.md) reached 85.37 F1 against 81.67 for the best equal-work fixed mixture on the second queue, +3.70 [2.65, 4.12]. It met all four one-point means on that panel at 1,535 calls. The primary scored 84.56. Neither result measures wall time.

**Which full-page gains survived?** [On 7,830 Natural Questions requests](evidence/ALMOND.md) short-answer F1 rose from 34.87 to 41.70, +6.82 [5.43, 8.22]. The earlier screen rule showed 80, 83 and 56 additional complete answers. The best direct answer reached 41.74, and the strongest direct screens showed 140, 180 and 210 more answers. The gain outside the prior short-answer panel was uncertain.

**Can we teach the reader to expose changed words?** [On 2,057 groups](evidence/CATNIP.md), confusing identical visible inputs at 48 words fell from 333 groups to 271. Required contrasts were visible in 1,780 groups against 1,722 earlier and 1,784 for the best direct selector. This tests the excerpt itself.

**Could the reader see the change?** [Conflicting answers to identical questions and views](evidence/THISTLE.md) made 333 of 2,057 groups impossible at 48 words and 35 at 112. At 224 none collided, yet the reader still missed 734 of 1,107 required verdict changes when the scope of negation moved. The short view and the full reader have different problems.

**What is the cost of protecting full sentences?** [Four fitting books](evidence/SYCAMORE-PILOT.md) allowed 56 of 120 exact phrases at 48 words with full sentences versus 59 with the narrower cue guard. All 69,120 ordered paths retained every earlier word. The full-sentence views had no broader cue omissions under the fixed splitter. The configurations share 120 requests.

**Does a phrase have to fit in the prompt?** [Among 720 fitting requests](evidence/SYCAMORE-CHECK.md), the prompt included 487 complete quotations. At 224 words, 539 could be shown by growing proposals inside their original passage with the answer key. No trained improvement follows from these counts.

**How far does a copied prefix point?** On [four training books](evidence/HAZEL-FIRST.md) the six-token direct forecast located 30 exact starts compared to 20 after one token. Four conditional starts included 53. Their preferred stops gave both exact boundaries somewhere among the four on 23 of 120 questions. These are fitting diagnostics.

**Can we detect when a first read adds little?** [A correction for repeated words](evidence/NECTARINE.md) matched the largest possible change in word F1 over all 4,096 small multiset pairs. At the twofold allowance of 1,535 calls, the primary led the fixed mixture by +3.17 [2.18, 3.76] on the second queue but fell 0.31 points short on overall F1 and 3.10 short on low-locator F1.

**Does combining readers preserve meaning?** [A group reward](evidence/LAVENDER.md) beat all 462 earlier choices by at least 2.33 points [0.24, 3.26] in complete group accuracy across widths. The 108 ordinary competitors with the same evidence took the lead. At 224 words our reader still failed to change 734 of 1,107 verdicts that should change when the scope of negation shifts.

**How far could we take that gain?** [At 1,504 calls](evidence/APRICOT.md) the first-queue selection still led the second queue’s fixed mixture by 3.52 [2.50, 3.98] F1, but lost 17.72 points [3.35, 38.10] against full reading on low-locator cases. Giving them more weight left too many questions without a first read.

**One reader kept all four one-point averages on both queues.** [At 1,664 calls per 2,048 questions](evidence/MINT.md) it beat the best equal-count mixture by 2.79 F1 [1.72, 3.25] on the second queue. Pricing 131,316 fixed choices lowered the twofold allowance to 1,535. The count ratio is 1.846× there. Hard-case safety and service time remain open.

**Did training on human negation edits transfer?** [The grouped reader](evidence/MYRTLE.md) kept 292 of 2,057 groups correct through zoom versus 336 after ordinary training. The apparent development gain reversed. On complete passages, it gained 14 pairs requiring an answer change but lost 22 requiring stability when the scope changed.

**Can we fix those errors at the same address?** [With the answer key](evidence/FIG.md), the first queue's hard group could reach only 62.13 of the required 66.20 F1 that way. Comparing the original proposal with already purchased replies instead could meet all four tolerant targets by changing at least 14 and 12 responses on the two queues. This is a feasibility test.

**Should a second read displace another question?** [Bidding again after each reply](evidence/LYCHEE.md) reached 84.61 F1 at 1,536 calls for 2,048 requests, +2.93 [1.91, 3.49] over the best fixed mixture. It missed the second queue's tolerance by 0.54 points. At 1,664 calls all four averages qualified on that queue but the counted advantage fell to 1.85×. The first queue's low-locator subgroup still failed.

**Can we protect the hard cases at 0.75 reads?** [Limiting each question to two reads](evidence/PAPAYA.md) reached 84.37 F1 against 81.68 for the best equal-work mixture, a gain of 2.69 [1.24, 3.50] with the original decisions and **[1.06, 3.48]** after [reallocating on every draw](evidence/GUAVA.md). The original ordering scored 79.63. The cap met three quality averages but missed overall F1 by 0.77 points on this queue. The earlier queue also failed the low-locator test. Adding 112 fixed-depth readers with adaptive ordering tightened the no-loss cost to 1.7445 reads.

**How cheap is the strongest fixed comparison?** [Raising the comparison to 54,404 entries](evidence/QUINCE.md) brought the cheapest one-point mixture down from 2.0915 to 1.5016 reads. No loss costs 1.7693. The earlier half-read policy still won at equal work by 5.18 answer points [3.75, 5.85] but missed quality. The earlier selected two-read policy is now more expensive than the fixed mixture even at no loss. The one-point target allows only 1,537 total reads for these 2,048 questions.

**Does half a read help?** [On 2,048 open questions](evidence/MANGO.md), allocating 1,024 passage calls improved answer F1 by 5.31 points [4.04, 5.93] over the best equal-count mixture in a 1,764-entry comparison. It still missed the floor by 2.12 points and lost 37.49 points on the 27 low-locator cases. A different field policy chosen on the first queue preserved all four second-queue means with two reads but lost its equal-count advantage. The earlier qualifying selective control took 1.007 reads.

**Can we teach the reader to reject distractors?** [A new fitting panel](evidence/ALMOND-INPUTS.md) keeps 10,946 questions and holds back 1,448 for checks. The first proposed passage contains 218 complete text answers among 471 annotated checking questions. Four reach 342 and sixteen reach 430. These figures describe what the reader can learn from. They do not measure answered questions.

**Did the larger search pay off?** [Exact placement for a fixed order](evidence/PEPPER.md) preserved every required passage, yet lost 2.07 points [−2.43, −1.80] to the strongest direct screens. At 224 words the number of complete visible answers rose from 2,704 to 2,716 to 2,718 as the cap on predicted events rose from 24 to 256 to 768. The main obstacle is deciding which of the conflicting predictions deserve space.

**Which part of zoom needs to change?** [Even a perfect choice among the earlier safe layouts](evidence/SAFFRON.md) cannot beat the strongest direct counts. [A search over all legal positions](evidence/BASIL.md) raised the answer-key limits by 394, 325 and 271. Matching the earlier protections while gaining 178, 134 and 107 net answers would put the system ahead on counts. That is about a third of the remaining feasible opportunities. Statistical confidence and semantic fidelity would still need separate checks.

**What did we actually recover?** On [7,830 human questions with distractors](evidence/BORAGE.md), training the reader and refitting lifted exact short-answer F1 from 26.59 to 34.87. The strongest direct comparison was 35.37. [Holding the trained reader, the equation and the word budgets fixed](evidence/TARRAGON.md), retaining 128 intervals instead of 24 added 21, 31 and 35 complete visible answers. All three gains survived the simultaneous check. The best direct choices still led. [Preserving every previously visible complete public passage](evidence/SAFFRON.md) added 8, 15 and 14 complete human passages with zero losses. The direct regression tied the expanded regression.

**A compact reader still needs help with the words.** [The source decision](evidence/SUMAC.md) improved to 93.36% against 82.03% for the earlier confidence rule on 1,024 supplied pairs. Answer F1 was 65.83 against 66.76 for that rule and 89.85 for the full adapted reader. Even forcing the correct passage gave only 68.83. Removing all local detail cost 18.08 points on the larger SQuAD diagnostic. The last increment to individual-token precision did not help reliably.

**The larger reader still misses changes of meaning.** On [the same 2,057 human-edited question groups](evidence/DAISY.md), Qwen3 4B with a trained score mapping reached 23.84% across widths, up from 10.37% with a smaller model. Stronger direct alternatives reached 24.02%. Full passages were insufficient in 785 of 1,107 cases where the answer should have changed.

**More answer words can cost context.** The [trained answer reader](evidence/BORAGE-SELECTION.md) gained 6.22 points on selection. After [fixing the interval method](evidence/TARRAGON-SELECTION.md), an [English transfer test](evidence/GINGER.md) found only 115 exact short answers among 1,031 requests. At 224 words [the selected field](evidence/TARRAGON-ENGLISH.md) showed 447 complete human answers against 446 for the best direct policy, a statistically inconclusive difference. Its complete-passage count fell from 399 to 197 compared with the earlier planner.

**The solver can share a correction across source intervals.** A [full-article calculation](evidence/TARRAGON-RESOLUTION.md) groups 247,106,150 fine states into 1,635,944 cells across 7,830 questions. The ratio is 151.05× for solver variables, conditional on preserving the internal weights. One sweep disagreed with the leading position of the high-precision reference on 1,724 questions. The $10^{-4}$ stop had no disagreements. [Correcting probabilities alone](evidence/SORREL-ORDER.md) improved combined loss on 6,797 pages and harmed none, but the leading containment choice lost 26 hits on balance.

**The reader learned to identify exact answer positions.** With [1,499 held-back positive passages](evidence/CUMIN.md), exact answers went from 559 to 965 (+27.08 points [24.51, 29.69]). This gain comes from extra human supervision. [The next comparison](BORAGE.md) gives the same improved observations to all direct rules and restores the distractors and unanswered questions.

**Planning all three screens reduced the cost of nesting.** [The 224-word shortfall](evidence/ANISE.md) against separate screens fell from 155 answers to 13. Visibility changed to 1,911 → 2,240 → 2,573 on the same 7,830 questions. Starting with the largest screen was just as competitive on average. Direct rules still led by 1.16, 0.77 and 0.65 points.

**A full article can contain the evidence without yielding an answer.** On [7,830 public Natural Questions pages](evidence/CARAWAY.md), [the nested display](evidence/FENNEL.md) showed 1,923 → 2,173 → 2,431 complete literal answers. The chosen pointers were exactly right on 594 → 601 → 616. Mean visibility beat continuous anchors by 5.21 points [4.65, 5.72] and trailed strong direct placements by 1.69 [−2.05, −1.35]. [Earlier words](evidence/ANISE-LIMITS.md) made 171 of 208 final losses to independently placed screens impossible to fix on the last screen alone. Only 87 of the 3,340 literal targets came from questions outside the earlier MRQA development panel.

**The additional learning set has its own control.** [The overlap filter](results/cumin_supply.csv) retained 51,441 of 104,071 supplied-passage examples after screening normalized question strings, KILT title keys, copied source text and data quality. The [training plan](CUMIN-TRAIN.md) reserves 1,499 of them for internal checks. This is separate from finding or answering a question on a full page.

**The reader saw more than it could answer.** [The human selection split](evidence/CHERVIL.md) contained 305 literal short answers. A neural excerpt covered the words for 279, but the list of answer candidates only included 178 exact sets. On all 887 questions the preselected field achieved 41.72 long and 21.14 short F1. The strongest direct decisions reached 42.92 and 22.77.

**The first paragraph improved on a human selection split.** [The 887-question development test](evidence/CARAWAY-LOCATE.md) found 203 exact long paragraphs first versus 190 for direct competitors. At 16 proposals, the same method trailed 400 to 401. The first-position gain did not clear the simultaneous uncertainty check, and the 2,615 out-of-fold fitting questions did not show a reliable gain. This comparison checks source location alone.

**Most references cannot be quoted verbatim even after normalization.** [Searching the entire source with the answer key](evidence/CILANTRO.md) found only 36 of 1,800 reference sequences. The cue guard permits 33. The reader found six. At the widest display, choosing a better 48-word answer from the words already visible could add up to 15.99 F1 points. Even a perfectly placed highlight anywhere in the book reaches only 54.61 F1 on average.

**The answer selector improved, and so did its competitors.** [Predicting the value of each word](evidence/MARIGOLD.md) raised mean F1 from the earlier best 25.57 to 33.56, a gain of 7.99 points [7.13, 8.53]. Direct controls using the new ideas reached 34.05. Excluding words already in the question left +1.16 [−0.06, +2.15] against the earlier options. Seven measurements changed 56 of 2,500,710 choices relative to the full length calculation. [A separate panel](CARAWAY.md) keeps entire pages, human annotations and unanswered questions for 7,830 requests.

**The reader can lose the answer even while keeping every earlier word.** [Highlighting a single interval](evidence/DILL.md) on unchanged excerpts raised mean F1 from 15.09 to 20.35. With the answer key, the best possible highlight improved from 42.05 to 49.37 F1 as the screen widened. The chosen highlight instead fell from 21.12 to 19.79. Simple direct alternatives still led. Only six exact answers remained at 224 words.

**A finer grid changed decisions without reliably finding better quotations.** [The completed prefix comparison](evidence/TULIP.md) showed that interpolating from every 16 words and sentence ends got some sign wrong for 1,532 of 1,800 requests. Measuring the additional values gave a −0.15 point change [−0.41, +0.09] in mean coverage with the same fitted response model. One direct reader choosing from the largest display back toward the smallest reached 719, 1,084 and 1,254 complete quotations.

**Repeating the question earned 37.87 F1 and zero exact answers.** The [independent source audit](evidence/SALVIA.md) verified all 1,800 records. Adding the question in front of a 16.00-F1 answer raised its score to 42.09 without contributing any new answer word. With all question words excluded, the earlier choice scored 20.17, the POPPY joint selector 22.89 and the strongest equally informed single direct choice 23.58. These word counts alone cannot test a change of meaning.

**The smaller budget did not rescue the selector.** [The observation rule](evidence/CRESS.md) spent 9,890 prompts for those 1,800 questions. A four-prompt initial ranking plus the remaining final replies needed 9,807 calls, with matching or better F1 and support at all three widths. At equal mean work the adaptive F1 deficit to a fixed mixture was 1.08 points [0.85, 1.45]. It also missed both quality floors against all-prompt reading.

**The new selector can find answers with more overlapping words.** [The joint result](evidence/POPPY.md) rose from 15.09 to 18.82 mean F1. It also lost 60 complete phrases and needed about 63 prompts per question. Strong direct choices with equal observations reached 20.54. The answer specialist reached 19.94, only +0.15 [−0.15, +0.43] over [selecting by length alone](evidence/THYME.md). Many replies are identical when their lengths match. F1 alone cannot identify better understanding.

**More information does not ensure better use of it.** A [reader trained on edits](evidence/BLUEBELL.md) kept the same answer for 972 of 1,107 scope changes requiring a different answer even when shown the entire passage. A [guarantee of exactly reproducing the book vote](evidence/VERBENA.md) requires at least 50,580 calls under independent unread responses. Half the best fixed order would permit only 42,207. The strongest observed adaptive order saved 7.1% over that fixed order.

**The book test now includes actual answers.** The [same reader on the same questions](evidence/FREESIA.md) saw the complete target phrase 696, 1,047 and 1,234 times. Answer F1 was 15.16, 15.20 and 14.90. There were 625 questions with a drop, including 102 whose support first became complete on that step. The [1,761,705 legal paths](evidence/PEONY.md) contain enough alternatives for a selector with the answer key to score 23.47 F1 under nesting, versus the 15.09 achieved. Relaxing nesting adds a further 0.90. This locates an opportunity. It does not supply a selector that can recognize it.

**The direction of confidence is a weak clue.** On [1,044 papers](evidence/ORCHID.md), adding a four-billion-parameter model's gradient to the same attention reader changed overlap by +0.005 points (−0.116 to +0.125). A stronger set of direct choices won at each width, including on 176 transfer papers and 919 remaining papers. Keeping all earlier words still allowed 95 main displays to omit words on a wider list of possible qualifications.

**A stopping decision cannot be the whole cost fix.** Reconstructing [30,000 initial answers](evidence/RUE.md) yielded 69.28 F1. The target leaves room for 2,450 full reads at the old price with everything else unchanged. Reaching the one-point quality floor requires at least 4,558 perfect repairs or 4,843 calls to the existing reader, even if every choice is made with the answer key. The count is a bound, the time conversion depends on price, and the actual hard-case results remain in view.

## Results after the 17 December 23:11 UTC checkpoint

**What can a higher resolution recover?** On [two fitting questions with 16 passages](evidence/PETAL.md), an eight-word grid including sentence ends retained only 42.1% of the up-and-down movement in relevance. The 258 actual samples agreed with a separate run at every shared point, but interpolating from them gave 43 wrong yes/no decisions at 1,370 unseen positions. We have an exact explanation of [what cancels in a cell](THEORY.md#940-what-a-finite-relevance-grid-does-and-does-not-determine). This finding is about the model. The useful question is how much correct evidence a finer measurement can buy.

**Fitting the field more accurately did not improve the winning quotation.** [Reconciling overlapping forecasts](evidence/GARDENIA.md) improved squared containment error on 1,800 of 1,800 questions. Even after reading 448,940 additional excerpts, the selected method gained just one complete phrase across 5,400 displays compared with the same procedure without the new information. The strongest alternatives won at each width.

**What happens to meaning?** On [7,240 human-written items](evidence/LILAC.md) with full passages supplied, FLAN-T5 small answered 48.83% correctly. It answered all four versions correctly on just 82 of 1,402 complete groups. When a change of scope required a different reply it held the original answer 996 times in 1,107 cases. The new evaluation uses those cases to distinguish preserving the text from understanding a change to it.

**The exact verifier improved again.** [Checking several excerpts](evidence/CROCUS.md) cut 6,177 perfect calls to 4,341. [Checking agreements and differences first](evidence/ZINNIA.md) took 3,383, versus 3,476 for the best newer comparison. Even knowing the shortest possible proof for every case would need 2,341. No exact method under this instrument can halve that competitor's bill. This rules out one verification shortcut. It leaves the reader's end-to-end speed question open.

## New results through 22:53 UTC

**The controlled negation failure has a precise repair and a strict boundary.** After moving the word *not* between two actors, the original reader returned the same answer to the yes/no question every time. [Ask complementary questions](evidence/HYACINTH.md) and all 216 pairs become correct. Subtracting the two direct yes/no scores works equally well. Both repairs require a particular two-person contrast. The grammar matched zero of 7,240 [CondaQA test questions and passages](results/lilac_inputs.csv).

**The improved book reader still falls short.** [Integrated question likelihood](evidence/MAGNOLIA.md) recovered 696, 1,047 and 1,234 complete supporting phrases versus the strongest of 80 nested cue-protected direct choices at 702, 1,054 and 1,224. For the long view the ten-hit advantage is uncertain. [Scoring earlier answers](evidence/LILY.md) also helped over always taking the newest answer, but a simpler mixture performed better. Six exact coordinates per word occurrence sufficed to choose a best-scoring reply on both finite panels when given the true occurrence information. Predicting those coordinates from the evidence remained the obstacle.

**Fewer verification calls did not mean less computation.** [Replanning](evidence/VIOLET.md) took 6,177 perfect single-interval questions compared with 6,922 for a direct choice among seven orders. The extra planning took 15.06 seconds. Even the hindsight lower bound for arbitrary single-interval checks is 3,616, above half of the new direct count. This is separate from measuring actual model inference.

## How much resolution is needed to tell who won?

Even a two-word grid with perfect containment answers [leaves room for the ranking to reverse](evidence/ANEMONE.md) on the older book comparison. Only 155 of 1,800 questions remain ambiguous. [Targeting the exact comparisons](evidence/ASTER.md) needs 18,488 ideal checks up front or 7,591 when asking about long passages first and stopping early. Given the actual answers after the fact, even perfect ordering of these checks needs 4,991. These are measurements of a comparison, with no speed claim for the reader.

## Findings after the 20:11 UTC checkpoint

**The new protected book reader is better than its predecessor but loses to the strongest direct choices.** On [1,800 questions at each width](evidence/AZALEA.md), complete protected quotations rose from 671, 995 and 1,172 to **700, 1,024 and 1,211**. The best direct choices recovered 702, 1,045 and 1,224. The matched reader without the extra derivatives was only two hits behind across all 5,400 views. [Diagnosing the short misses](evidence/CAMELLIA.md), 376 of 485 affordable failures showed none of the required positions. Only 14 complete reference answers occur literally anywhere in the corresponding books. This makes an independent answer test essential.

**The display limit is now known exactly on the novel panel.** [Counting whole marked paragraphs](evidence/DAHLIA.md), even perfect selection can finish **0, 0 and 16 of 509** four-source questions at the three requested widths. At 4,096 words the upper bound is 495. For all 1,953 requests we found a nested sequence reaching every independent coverage maximum. This justifies looking for shorter, self-contained quotations while keeping the original completion test.

**Scoring changes how book retrieval looks.** [The same 3,000 returned contexts](evidence/WISTERIA.md) at 4,096 tokens contain 2,381 complete literal phrases. A reference-only punctuation transformation gives 1,671 successes under the comparison pipeline. We keep the original score and the independent literal result side by side.

**We can bound numerical resolution for one field.** With at least 0.01% of each head's attention outside a fixed selection, [17 optimally placed samples](evidence/JASMINE.md) are necessary and sufficient in the stated observation model to answer every later visibility request within a millionth of the response scale. This result applies to a particular fixed-derivative response. It gives no guarantee for a new question, a changed set of words or the final model answer.

## What the 20:11 UTC checkpoint added

The [earlier checkpoint](https://github.com/arjmandi/vectorai/commit/de02c3f297cd2e55754f6075a0ba8fd4d56f4cd7) included CEDAR, ELM and the first prepared-book timings. The [next commit](https://github.com/arjmandi/vectorai/commit/0e706095554aa4a118e8ba6d80dd3ee8dbdda3ef) added the 25 studies below. Read the rows in order within a question. The figures use different inputs and denominators, so their speedups cannot be multiplied.

### Which words deserve more computation?

| Experiment | Observation | Consequence |
|---|---|---|
| [ROWAN](evidence/ROWAN.md) | The smaller-precision teacher preserved 74,415 of 74,546 spans on 37,273 questions. | Record the 131 differences before crediting a prediction model. |
| [MAPLE](evidence/MAPLE.md) | At half length the learned influence signal kept 1,544 of 2,048 original choices versus 1,482 with attention. Gain +3.03 points [1.44, 4.76]. | It can predict useful context. Agreement with the teacher alone cannot establish correctness. |
| [OAK](evidence/OAK.md) and [YEW](evidence/YEW.md) | Planning covered 16,777,217 integer budgets in 1.097 seconds on simulated inputs. A quarter of passage work became 42.2% of padded positions in real batches. | Charge all question and padding positions, plus prediction. |
| [PINE](evidence/PINE.md) | At quarter passage work on 1,024 supplied pairs, human-reference F1 was 85.52 against 81.82 for attention. Gain +3.70 [2.44, 5.09]. Removing diffusion cost 0.38 [−0.48, 1.28]. | Use the influence forecast. The incremental value of solving the heat equation is uncertain. |
| [PEAR](evidence/PEAR.md) | On a 2,048-question queue the shortened reader gave 83.90 F1 against 85.51 in the previous queue and 86.15 with all eight. | Better location alone was insufficient. The answer words still mattered. |
| [ASH](evidence/ASH.md) | Reconstructing absent scores helped one probability metric. Human F1 moved +0.011 [−0.081, 0.098]. | Check actual answers when refining the numerical solution. |
| [CHESTNUT](evidence/CHESTNUT.md) and [ASPEN](evidence/ASPEN.md) | A bound for one attention query improved in simulation. On actual passages a 5.60 GB cache raised 79.71 to 81.95 F1, below the adapted reader's 85.52. | The local guarantee did not justify the storage. |
| [POPLAR](evidence/POPLAR.md) | Let each departing word send its current key and value once. F1 rose from 85.52 to 86.91, +1.39 [0.51, 2.32] for 3.73% additional dense arithmetic. | The clearest improvement to the shortened reader. At the wider setting F1 reached 88.44. |
| [LAUREL](evidence/LAUREL.md) | Training on whole phrases reached 86.56 F1, compared with 86.44 for equally long training and 86.91 before further training. | Neither primary comparison passed. Keep the prior reader. |

### Which savings survived implementation?

| Experiment | Observation | Consequence |
|---|---|---|
| [FIR](evidence/FIR.md) and [CYPRESS](evidence/CYPRESS.md) | On 2,053 other questions preparation fell from 3.33 to 2.01 seconds with all 14,215,658 values preserved. | Both readers can use this schedule. |
| [SEQUOIA](evidence/SEQUOIA.md) | Regrouping and using real rows for dense calculations brought arithmetic from 61.72% to 48.62% in the respective accounting. | Test movement and padding on the actual device. |
| [TEAK](evidence/TEAK.md) | The best rectangular grouping costs between 49.9720% and 49.9845% of padded full arithmetic, or about 51.77% against unpadded reading. | Batching alone gives little room for overhead. |
| [HEMLOCK](evidence/HEMLOCK.md) | Regrouping at each cut was fastest at **1.67×**. Check F1 was 88.42 and source accuracy 96.39%, versus 89.20 and 96.00% for original full reading and 89.85 and 97.17% for adapted full reading. | Missed 2× and was 1.43 F1 points below the adapted reader. Reordering changed one delivered answer. |

### What can an equation actually preserve?

| Experiment | Finding |
|---|---|
| [HICKORY](evidence/HICKORY.md), [JUNIPER](evidence/JUNIPER.md) and [REDWOOD](evidence/REDWOOD.md) | Training complete nested paths failed to beat the best controls on paper summaries. At 2,048 levels a corrected centered update reached 1.00717 against 1.01113 for the exponential update, with optimum 1. The original advantage disappeared. |
| [WALNUT](evidence/WALNUT.md) and [ACORN](evidence/ACORN.md) | Counts stratified by length preserve every expected word F1 request. Swapping the colors of two fruits shows why they lose binding. On 2,020 actual passages the reduction from distinct word bags to independent coordinates was only 1.20×. |
| [OLIVE](evidence/OLIVE.md) and [LIME](evidence/LIME.md) | The sufficient probability for one particular answer fell from 79.19% to 50.82% with the right length information. A phrase of zero probability can still be the best answer for expected overlap. |
| [PLUM](evidence/PLUM.md) and [BEECH](evidence/BEECH.md) | The exact decoder preserved every quotation. Preparation fell from 41.81 to 0.512 seconds and decisions from 700 to 151 ms. A simpler endpoint rule took only 28 ms. These are post-inference costs. |

For the scientific, architectural and engineering priorities, see [the gap analysis](GAPS.md). For decision rules, see the [original protocol](PROTOCOL.md) and the [later requirements](GOALS-UPDATE.md).
