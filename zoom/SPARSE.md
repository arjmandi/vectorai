# Can we locate a quotation before embedding a book?

[Task and split](GUTEN.md) · [Earlier local field](evidence/GUTEN-RETRIEVAL.md) · [Accelerated comparator](SPARSE-WRITE.md) · [Reading in two rounds](evidence/DEFER-LIVE.md)

**Problem.** The teacher creates a question from one passage. Only the book, its existing passage boundaries and the current question can be used. Can words from the question initiate a field that identifies the supporting phrase without computing or consulting a single book or question embedding? A subsequent joint reader may inspect a limited number of regions. Call the retrieval stage sparse, reserving any neural input in the latter stage for the cost account. This approach still uses a searchable copy of the book.

## The law and its competitors

Use the term normalization, ignored words, original passages, local cores, halos, 20 distinct parents and 32 candidates defined earlier. For each distinct retained stem $i$, let $m$ count book cores, $c_i$ count cores containing the stem, and $a_i=(m+1)/(4(c_i+1/2))$. For each word $x$ use the distance $d_i(x)$ to its nearest occurrence **in the same passage**. If absent use zero for that entire term. At scale $t$ solve

$$
u'_i(d)=-2u_i(d)/(t+d),\qquad u_i(0)=a_i,\qquad
F_t(x)=\sum_i \log(1+u_i(d_i(x))).
$$

Exponentiating $F$ gives the sum of products over all subsets of distinct matching terms, including the constant one. A word repeated a hundred times still contributes one term. Each interaction is local to one proposed word position. This is a deterministic law, without an interpretation of the resulting number as a calibrated probability. Its inputs are sparse text addresses. The learned models enter later. Compare with the direct weighted coverage $B_t(x)=\sum_i\log(1+a_i)\,\mathbf{1}[d_i(x)\le t]$ using the same address list and rarity.

- Compute the maximum and its earliest position within every core for $F$. For the step function $B$, use the middle of the first consecutive run of maxima rounded down. Use the core midpoint for both if no clue is available anywhere in the passage. Test $t=12,40,120$ words. Prove that the solver uses no more than the posts and endpoints for $F$ and no more than the interval changes and core boundaries for $B$. Verify maxima and positions against scanning all words. Test the exact sparse algorithm on random examples, ties, passages with no matches and the books.
- Two BM25 signals use the entire passage and the best local BM25 among its cores, retaining the earlier normalization. The **bag** combines these and uses the core midpoint. The **box** also receives each of the three maxima of $B$. The **product** adds the three maxima of $F$ to BM25. **Both** uses all eight signals. Compare with the earlier **pair** law that let clues propagate across passage boundaries. For box, product and both, use the medium scale for the main location and the shortest for an alternative. In both, use the medium box location as the alternative to the medium product location.
- For each system sum reciprocal ranks with offset 8 within each book, at parent level and separately using the local signals about each core. Combine the two rankings and use the earlier coverage rule. Rank ties receive their average ranks and final ties prefer the earlier document location. No other question can influence a ranking. Check the generating passage only as a diagnostic after freezing decisions. Compare containment at ranks 1, 2, 5, 10 and 20 with the original BM25, BGE and dense plus lexical combinations, and the previous system using several rerankers.

Use the same unmarked requests and split as the original test. We have already seen aggregate results from earlier studies on all books and examined training examples. This is a further diagnostic. Report the result of the **product** compared with **box** as the primary comparison for the new law. Report both, bag, pair and each individual component even if a different signal wins. Separate evidence that position helps from evidence that this differential equation helps. Use paired 95% percentile intervals over 10,000 resamples of the 60 evaluation books, seed 201232. Also report the entire 100-book panel without calling it a new test set.

## From ranking to evidence

Form one joint observation per distinct question and candidate in the union of the five shortlists. Each candidate is processed independently with the earlier answer model. Share observations only for comparing numerical strategies. This sharing will never be credited as a reduction in live service time. Keep every observed response local. Record and seal all five ordered lists, model calls and ranked passage predictions before fitting the new reader or opening labels for this study.

Fit the position and extent models on 24 training books for each system, using the earlier training labels, optimization settings, credit distribution and exact view solver. Only features calculated by the given system and purchased replies can be used. Retain the initial prediction for unobserved sites. Compare fixed counts, the earlier one- and two-round choices and policies that reconsider after each observation. Select rules on the 16 validation books. Set the selection details before measuring validation evidence.

The previously agreed sample target remains 2,682 complete phrases across 5,400 views on 60 evaluation books and zero lost words as they expand. Also test a one-point margin against the strongest available reader. Validate each delivery using the actual book characters. Time the fastest eligible competing fixed and adaptive services using their respective indexes, including the accelerated dense rival. Report a prepared index, a new book and the crossover separately. A gain in one component or against a slow writer cannot establish the twofold goal. Keep comparison to external systems separate unless their task, input, budget, score and cost are aligned.
