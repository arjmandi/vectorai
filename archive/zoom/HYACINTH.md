# Can identifying the actor repair a yes-or-no answer?

[Failure on an intact statement](FREESIA-PAIRS.md) · [Earlier numeric results](results/freesia_paired_results.csv) · [Decision criteria](GOALS-UPDATE.md)

Exploratory response to the frozen small reader's **zero** fully correct yes/no pairs out of 216. No claim of independent confirmation. The other three kinds of question keep their original scores. Report the 216 affected pairs and any change on the original denominator of 864. Retain the mechanical parser that already answers all 864 in this narrow language.

## Hypothesis

Conditional on an explicit contrast between two people, the sign of a direct yes/no log likelihood ratio can be dominated by a model preference for one label. If the names of the two actors in the display are $A,B$, ask separately for the actor $+$ and the excluded actor $-$. Assign the two roles jointly, maximizing the sum of the two answer log likelihoods under a one-to-one assignment. In the signed difference

$$
d = \ell(+,A)+\ell(-,B)-\ell(+,B)-\ell(-,A),
$$

every additive name or question preference cancels. No normalization by number of name tokens. Use complete sequences including the terminal symbol. The primary score uses $A$ for the person queried, and answers yes if $d>0$, no otherwise. This assumes exactly one of the two actors performed the action. It cannot safely decide a case with no such contrast on that basis alone.

## Lock before scoring

- Evaluate each version independently. The inference interface is a single question and its display. Extract the queried actor and base verb from a question of the form **Did …?**. Find candidate names by capitalized names before *did* in the display. No reading the presence or position of **not** to choose an actor. If the contrast is unavailable, fall back to ordinary yes/no likelihood. Include the missing case and report its frequency. No access to sister examples, scenario identifier, action class or true labels in the scorer.
- Preserve the model, weights, prompt frame, punctuation and three exact nested exposures. Compare unmodified greedy generation, lowercase forced answers, first-token scores, direct instructions choosing **yes or no** in both orders, and the same ordinary question about the other name with the first answer's odds minus those for the other. Compare taking either role alone, the original generated role answer alone in each polarity and a simple vote of the two generated roles falling back to direct likelihood for an unresolved vote. Transform a base verb to simple past in the affirmative role question. Test **Who did …?** without inflection as a robustness check. Also exchange both name strings in the display and all probes consistently and average the two signed margins as a secondary symmetry check. Do not query another example.
- The direct and alternative assignment rules may use a joint observation per question for this diagnostic. Include the logical prompt and target counts for each rule. Report the physical work for the whole grid. Charge each question in a deployment comparison, including the second question for joint assignment. No speed claim. Compare padded scoring to independent unpadded evaluation. Freeze likelihoods before computing test grades. Keep names and answer text out of result files.
- Keep both versions, each width, all 12 name groups and all six verbs. Primary measure is both answers correct per pair. Require a positive difference against the strongest tested **direct model** approach that does not use a role question, reselected per draw, separately at the three widths and on average. Also include the best single role and the parser as stricter comparisons. Give 10,000 paired resamples of name groups and simultaneous lower limits across four endpoints. A change to a word can falsify robustness even if average performance improves. Check the original literal question and every expanded rendering. Report a joined all-width test. Follow with human-authored contrast sets and report which grammar assumptions survive. No task-wide claim from synthetic prompts.
