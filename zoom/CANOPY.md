# Can we price the human value of a second read?

[Why a pair can help](THEORY.md#646-why-a-second-observation-can-improve-human-utility) · [A closed form for all graded subsets](THEORY.md#647-a-signed-field-for-every-subset-of-graded-replies) · [The same stored observations](BEACON.md)

The [agreement forecast](BEACON-FIT.md) predicts what the full reader would do. A different question matters to the user. Does spending more buy a better answer according to the human reference? A paid reply can displace an earlier correct one. A predictor that separately estimates which candidate wins and how good each candidate is, then multiplies the predictions, overlooks the very reason to pay to examine multiple answers.

A related optimization problem chooses what to make available when a customer has a [random ranking over alternatives](https://arxiv.org/abs/2105.10433). [Assortment optimization with decision forests](https://optimization-online.org/wp-content/uploads/2021/03/akchen_misic_AODF_R1_final.pdf) also includes decisions driven by random preference lists. For this reader the reward of each response can depend on the very scores used to rank it. The price is charged for all selected items even though the reader returns just one.

## Representation and resolution

Let each retrieved candidate $j$ have a set of rivals that would outrank it in the full scoring order. A paid selection returns the true source $j$ exactly when the source is selected and none of these rivals are selected. Predict the following using only the nine visible arrays of the previous trial.

1. The probability the source is $j$, the expected token F1 of its full reply if correct and the corresponding expectation for its cheap quotation. Estimate these for every candidate. A missing source can have positive probability.
2. Split the mass for $j$ in two using the expected F1 on the correct source. In training each comparison with a correct source contributes its actual full reply's F1 to the first group and the complementary amount to the second. With unit utility for locating the true source, both groups contribute. Only the first contributes to correctly sourced F1. All membership variables are integrated out before a decision.
3. For each group separately estimate how often each rival would outrank that source, and how often the full set would contain *any* such rival. Each rival order is an event about a **future** paid comparison. Only the predicted event probabilities may enter a purchase.

The field computes the expected value of a decision from these quantities. To do this we need the joint law of the rival events. Under the [maximum entropy principle](https://journals.aps.org/pr/abstract/10.1103/PhysRev.106.620), use the law of largest entropy given the predicted single-rival frequencies and the single overall probability of a loss to at least one rival. Keep single-rival predictions fixed and move the latter probability into its sharp feasibility interval if necessary. There is a scalar equation to solve for each row and source. No Monte Carlo rollout or iterative evaluation of all permutations is needed. This is the primary proposal.

The empty decision retains the locator. Other decisions charge for every complete reply they request and return the winner among those. The forecast values correct source and F1 on that source. The quality screens still measure ordinary F1 including accidental word overlap on an incorrect source. Report correctly sourced F1 separately.

## Planned comparisons

Keep the previous [training and selection samples](BEACON-FIT.md), 3,072 questions each, with the same learner size, price grid, placement premiums and selection rules. The earlier forecasts and the choices on those design questions are already known. The panel action results of this new scoring pass have not yet been evaluated. These three evaluation collections were used previously. No new policy may be fitted or selected on them.

- **No competition.** Every selected true source would win. This overstates the value of reading many items.
- **Independent events.** Use individual rival probabilities without the extra prediction.
- **Common event.** Nest every competitor's event under one random threshold, which minimizes the probability of losing at least once.
- **Largest possible loss on a subset.** Use the upper union bound clipped to one for that subset. Different subsets need not have the same attaining law.
- **All and one.** Join the forecast of any loss to all the separate estimates by the entropy rule. Also test the same calculation with shared probabilities across both F1 groups. Try the full law with no placement premiums and with only retrieval prefixes.
- **Score and utility separated.** Let each paid singleton's expected utility be independent of winning. Give this model the best singleton and the cheap quotation at every price. By §646 no larger set can give a strict gain under those assumptions.
- **Direct control.** Compare against the frozen [predicted full-reader winner](evidence/BEACON-DESIGN.md), its raw locator variant, the strongest design setting at a one-read budget among those two, and the same fixed-count envelope. No extra price is charged to the controls for solving a field.

Use an additional **diagnosis of the representation**, independent of how useful the trained predictor is. On the selection article sample and separately on the evaluation data, form true conditional rival statistics by pooling occurrences of each retrieved correct rank and each F1 group, with optional stratification by locator rank. Measure how well the resulting probabilities recover the entire subset survival curve in their own population. Compare the union bounds, independent estimate and the additional full-set constraint. Exclude the empty set of rivals, singletons and the full set when measuring interpolation. Fit these group means only for the diagnosis. Never use them for routing. Check bisection resolution and the exact boundary cases on synthetic data. Report where finer solutions cease to help.

## Claims

Fit the source and conditional-utility models on training data with CatBoost, 192 rounds, depth five, L2 regularization 4, learning rate 0.08 and fixed seeds. Scale the eight source probabilities to have sum at most one. Reuse the earlier learned source predictor before its normalization. Use binary cross entropy including weighted or fractional labels. Each positive rank contributes seven pair observations per group. Include direct competitor differences and question-level features. Evaluate on replay of the same captured observations. The standard controls operate on that same table.

Use the same 10,000 paired article resamples within collection and 1% one-sided tails on the five primary conditions as in the previous trial. The primary method uses the separate groups and premiums, chosen on the four one-point limits. Test the one-read objective. For each family report the settings selected at 0.5, 0.9 and 1 read on the design sample, plus the settings for all four quality screens with 0, 0.5 and 1 point of allowed loss. Report the realized counts, groups, correct source, agreement, ordinary and correctly sourced F1. Evaluate possible improvements in F1 at equal mean reads against the question-independent envelope, and show paired differences to the closest controls. These are counts and numerical comparisons. Meeting the service time goal would require measuring an actual reader.

The additional probability and fine numerical solve are useful if they improve a decision. A smaller in-sample error on the intermediate conditional distribution alone does not establish a service gain.
