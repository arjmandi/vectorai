# Can we decide which words need twelve layers, six layers or none?

[Teacher effects](ROWAN.md) · [A prediction before reading](MAPLE.md) · [Exact resource allocation](OAK.md) · [Service benchmark](evidence/QUEUE-LIVE.md)

**Problem.** A crop can remove the fact that changes the answer. A full joint reader is expensive even when we already know roughly where the answer lies. Try spending the first six layers on words that explain the question and all twelve layers only on possible answers and essential context.

This study is a controlled comparison on earlier development articles. It supplies two candidates per request to all readers. A later service comparison must pay to retrieve the candidates as well. A document forecast or an endpoint selected from the full teacher on a new question is forbidden as an input to any shortened reader.

## Scientific hypothesis

Let $p$ be the average of the two predicted endpoint distributions. Let $g$ and $l$ be the predicted context distributions for the full reader and its last six layers. They are unit masses on passage positions. Use the same frozen small network for all methods. Reserve the most likely answer position for both blocks, breaking ties by the earlier position. For each other position assign cumulative values

$$
U_i(0)=0,\quad U_i(1)=.45(g_i-.25 l_i),\quad U_i(2)=.55p_i+.45g_i.
$$

The quarter is an explicit modeling choice. The whole and late signals have separate normalizations. This formula distinguishes losing all access to a word from losing only its later context and its status as a possible endpoint. There is no assumption that a negative first gain makes a final answer position useless. Round the two marginal gains separately at $10^{-8}$ and use the exact integer solver.

**Main model.** Apply four explicit steps of size $1/4$ of the heat equation on a path with reflecting ends to both $g$ and $l$. Mix that result with equal mass on the original signal. Leave $p$ unchanged. This moves some context priority to neighboring words. Compare to the same equation at time zero with identical input scores. Check the original forecast, the context mixture and the allocation separately.

Give every method $2\lceil f n\rceil$ units on a passage of $n$ positions for $f$ equal to one eighth, one quarter and one half. All keep the whole question, the start token and both separators throughout. Compare the main method with the unsmoothed one, a nested price order without integer repairs, a forecast of received attention in both context channels, a one-block list at fixed mixed priority $.55p+.45g$, endpoints alone and the contiguous interval of the allotted length with highest endpoint mass. Add a matched control that uses **exactly the same number of rows in each half as the main method** and selects them by $.55p+.45a$ with $a$ the attention forecast. This control uses the proposed method's counts. It cannot establish independent savings in the allocation stage.

## Architecture and fit

Run the original reader on the retained first positions with their original absolute positions and token types. After six layers remove the positions paid for only once. The endpoint decoder is unchanged, with original wordpiece coordinates, a maximum length of 30 and access to the actual intervening text. A position removed before the end is never an endpoint.

Measure the frozen reader and a single adapted version of the same network with **every** selector. Initialize from the original reader. Keep embeddings fixed and fit the encoder and answer head on the 74,546 training pairs used for the predictor. Use two passes with a shuffled mixture of selectors and rates. Hold the predictor fixed. Training exposures reuse predictions on the same fitting articles. Report the cost and do not assume the fitting distribution matches new questions. Choose by lowest held-out loss at the main quarter budget on the previous tuning pairs.

For each endpoint the teacher distribution includes the original null option and all document positions at temperature 1.35. Restrict its mass to the surviving endpoints and the null. Weight the conditional divergence by the remaining mass so a missing high-probability answer has little effect on that signal. Add a small robust absolute-score loss and cross-entropy against the first human annotation where its endpoints survive. A missing positive receives no hard target. The different paragraph has a null target under the annotated-source convention even if it happens to contain a possible answer.

## Decision and uncertainty

On the 1,024 *check* requests from the [predictor test](MAPLE.md), compare the full reader with the two versions at all three rates. Keep source and rival scores before revealing correctness. Select the higher best-span score minus half the no-answer score without a retrieval prior. Use source order in the original collection for ties. Measure source accuracy, answer F1 against the human reference, F1 when given the right passage, exact agreement with the full reader's spans, missing endpoints and changes caused by context. Count actual and padded token-layers. Frozen weights and full access provide the primary reference. Also test giving the adapted reader full access.

Primary comparisons at one quarter in the adapted reader use paired article resampling (10,000 draws) on two-candidate F1. Require a positive lower 95% limit against **both** the matched attention list and the best contiguous interval. To call the shorter reader competitive, also require lower limits above −1 percentage point versus the original full reader on F1 and correct source. Report the same budget with the other methods regardless of outcome, including how often the exact repair actually changed the read. Other comparisons are exploratory. This is a more demanding design test than comparing retained teacher attention. No inference speedup follows from a reduction in word counts alone.
