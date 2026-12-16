# Can a paid observation travel beyond its own source?

[Question](INFLUENCE.md) · [Earlier relationship model](PIVOT-FIT.md) · [First-stage scores](ROLES-MENU.md)

**16 December 2026 in Berlin.** During acquisition on development titles we inspected the range of the first batch of numerical observations to set positive and negative response levels. No outcome computed with these reviews has been inspected. This document fixes the family before model fitting. Per question let $a$ be the 512 raw pre-price logits and let $z$ contain the replies for just the paid prefix. Use the same frozen source order, address prices, small encoder and four vote columns from the [role experiment](ROLES-FIT.md). The reader gets its own ranker's 96 most promising addresses in order, of which it may inspect 8, 24, 48, 64 or 96.

## A field with 48 channels

Select at most 48 recurring words in the book that occur in the initial proposals. Use the established case-folded [content vocabulary](src/connections.py). Give preference to terms occurring in the question, likely protagonists, repeated mentions in promising paragraphs and unusually concentrated support relative to frequency in the whole book. This is a fixed formula, with no supplied character list. Use only text and cheap scores to build the graph. Use a weighted nonnegative incidence $A$ between addresses and these words. Let $B$ be the row- and column-degree normalization $D^{-1/2} A E^{-1/2}$ with zero inverse on empty rows. The symmetric matrix $P=BB^\top$ has norm at most one.

An observation seeds its address with channels for whether the passage was read, the intensity of a positive or negative reply, agreement with its existing rank and the parts of the question it matches. Unread passages have exactly zero seed. Let the matrix of seeds be $H$. For $0\le\alpha<1$ solve

$$
 \dot F= -(I-\alpha P)F+(1-\alpha) P H,\qquad F(0)=0.
$$

At equilibrium a payment at $j$ contributes to $i$ through $K=(1-\alpha)B(I-\alpha B^\top B)^{-1} B^\top$. Keep $KH-\operatorname{diag}(K) H$, with the diagonal interpreted as a diagonal matrix. A reply is allowed to appear as a *local* fact only in the common features. Its numerical value cannot reach its own address through any number of graph edges in the new features. Check the derivative directly. This deletion matters even for the one-step calculation.

## Five comparisons

1. **Paid.** Apply the previous [correction model](experiments/race_merge.py) to the paid addresses, allowing both ridge and tree models or their mean. The other addresses retain their first-stage scores. Use the five stated depths in calibration.
2. **Local.** Allow one additive correction to every address. Include first-stage scores, word budget, position, each address's own votes, per-request review summaries and the paid correction features at addresses with replies. Include local degree and topic observations available without a second opinion.
3. **One.** Add only direct communication through shared terms, $\alpha=0$.
4. **Field.** Add communication through paths of all lengths, $\alpha=0.85$. This is primary. Use the same number of inputs and the same learning procedure as One.
5. **Broken.** Rotate the association of the replies to the paid senders by half the paid width in the new channels only. Preserve the actual paid local replies. Use the same evolution as Field. This tests whether the trained correction benefits from the actual alignment. It is not a no-information control.

Use book number modulo four for held-out pairs among the eight development titles. For Paid fit the standard weighted ridge and 116 trees. For each of the other four fit 156 trees of depth six, rate 0.075, leaf penalty 8, 64 feature borders, seed 1681. Model the log odds relative to the raw first-stage predictor. Use all uniquely located development positives among the available entries and all first 32 by the first-stage logit. Sample 48 additional addresses uniformly without replacement from the remaining 480. Upweight those additional negatives by ten. Share this sample across every depth and every comparison on all 512 addresses. Weight the five versions equally. The observed response widths are real. No deemed negative may replace a missing positive.

For each method and width choose the correction multiplier from 0.5, 0.75 or 1, and the coefficient of $\log(\exp(c_i/1024)-1)$ from 0.5, 0.75, 1 or 1.25, where $c_i$ is the word count. In Paid jointly choose the three ways to combine the corrections. Maximize completion plus half coverage averaged first within title, then by title. Prefer a smaller multiplier, a lower price, then alphabetical order. Also report the best development depth and the shallowest within 0.01 reward of it. Fit on all eight development titles for the final decisions. Preserve the plain logit control at its earlier price. Log inclusion probabilities using independent logistic calibration only as diagnostics.

## Evidence and risk

Primary comparisons use **64 checks** so the previous inexpensive reader has the same number of purchases. Test Field minus Paid, Local, One and Broken on completion and coverage, each on the primary and four-source panels. This gives 16 comparisons. Add two each on the primary panel against the [live static 64 and contextual 96 controls](evidence/SWIFT.md) for a family of 20. Use 20,000 paired title resamples with ordinary and Bonferroni-adjusted intervals. Other contrasts are diagnostic. Only a positive adjusted difference against both Local and One licenses a claim of useful long paths for the corresponding endpoint. Keep a direct ablation computing the same equilibrium by a finite-dimensional solve. Report the 256, 512, 1,024 and 1,536-word nested levels separately from the fresh 1,024-word display and measure possible completions and changes among missed four-source requests. Preserve successful and failed comparisons alike.

An approximation that agrees on winning addresses is useful only at the tested limits. Confirm elapsed results separately before interpreting a change in response count as time saved. The propagation is an application of an established [graph diffusion principle](https://arxiv.org/abs/1911.05485). Isolating what travels between correctly addressed passages is the experiment here.
