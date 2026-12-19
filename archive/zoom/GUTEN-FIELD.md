# Solve a location field at its possible maxima

[Book task](GUTEN.md) · [Passage and neighborhood](GUTEN-READ.md) · [Earlier positional language model](https://www.cse.iitb.ac.in/~soumen/readings/papers/LvZ2009positional.pdf)

In a long book several names may occur hundreds of times. The request names a particular meeting. Look for an address where several **different** clues are nearby. A long run of the same name should not count as a meeting. This case allows a complete calculation with a small number of samples. The positional interpretation is related to earlier work propagating word frequencies around each possible position. Here two changes matter mathematically. Each term contributes only its nearest occurrence, and score includes simultaneous contributions from distinct clues.

## Input and controls

Use alphanumeric runs in the original words, lowercase and apply the existing Snowball English stemmer to ASCII runs longer than three. For BM25, count distinct query stems once each. Use the actual frequencies and total stem counts for each original passage or padded neighborhood, $k_1=1.2$, $b=0.75$, and inverse frequency $\log((N+1)/(df+0.5))$. Aggregate neighborhoods by maximum per passage. Include every stem in this control.

For the field, keep one address per distinct whitespace word with a matching stem. Use each distinct query stem once. Omit a fixed list of English function words, any stem shorter than two characters, and any term absent from the source. Weight by the square root of the inverse frequency above, computed on the unpadded parts. A query with no surviving clue has a zero field. Allow a clue to influence both sides of a passage boundary. The retrieved passage is still the original, unaltered candidate.

## Equation

At integer word $x$ and term $j$ let $d$ denote the distance to the nearest occurrence of $j$. For travel scale $t>0$, start at value one at every occurrence and solve
$$
 u'_t(d)=-2u_t(d)/(t+d),\qquad u_t(0)=1.
$$
This directed propagation gives $(t/(t+d))^2$. Take the stronger of the two directions of arrival. Weight the mixture of 35% at 18 words and 65% at 72 words by term rarity to get $e_j(x)$. The primary score uses a first-order and a pair contribution
$$
 P(x)=\sum_j e_j(x)+\sum_{j<k} e_j(x)e_k(x).
$$
A control uses the first sum alone. This is a relative score. No interpretation as a calibrated probability or a learned law of the book is implied. A trained neural source predictor and answer reader are separate controls and potential inputs to a later model.

## Test

For each unpadded part record its largest score and the earliest word with that score, then aggregate by original passage. Compare on every question and every part with visiting every word in double precision using the same arithmetic. The proposed search samples both end words and only those interior words where some clue occurs. Grids at 96, 16 and 4 words start anew at each part and always include the last word. Report positions used, disagreement in locations and scores, retrieval quality, and time for a complete book of requests. The timing control includes both searches' input checks and output allocations. Query tokenization, dictionary preparation, neural calls, writing the record and producing the view are separate. Require exact agreement at every address and fewer than one quarter of word samples. No claim about freeing a model call follows from the numerical speed.

Keep all solver outputs separate from grading. Use sampling, direct integration and pointwise evidence as additional comparisons under the same book split. No choices depend on which question was generated first.
