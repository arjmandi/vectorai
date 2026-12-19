# Can estimating the value of one more read beat a confidence threshold?

The [real reader comparison](results/lens_decisions.csv) left almost no difference between a direct threshold and a score with a bounded update at the same tolerance. Shrinking only a later calculation cannot shorten the part already used for retrieval and the first call. This is an exploratory follow-up under [the small-reader plan](SLIM.md). The earlier SQuAD and transfer results for other systems have been examined. No primary success criterion changes.

## Scientific target

Given a question and a set of addresses, an action can open a predicted span, use a small question-conditioned verifier, request a full read, or inspect a competing address. If a reader can already answer a question correctly, low confidence by itself is insufficient reason to spend more. If every available continuation would still fail, extra work is also wasted. Learn the conditional difference in value between the next available actions on the same question. Fit these differences on training examples only. Use a weighted sum of answer F1 and correct source to choose a policy. Report each component and exact match separately. Do not feed reference spans, true paragraph ranks or actual answers to any gate.

## Comparison

1. Measure the six different small readers at equal fixed depths 1, 2, 4 and 8. Give them direct lexical/dense proposals and the same additional token predictor available to the larger reader. Vary only the allowed scoring rules on tune data. Compare a model's own null margin, raw evidence and log confidence. Display the accuracy if the correct address had been handed to each reader as a diagnostic only.
2. With the proposal order fixed, compare stopping on confidence, a fixed number of small-model reads, direct acceptance for good initial spans, and learned estimates of improvement from a larger reader. Compare nonadaptive mixtures and versions using the same inputs. Treat the first full call separately from the value of reviewing more addresses. Evaluate a stopping price and the effect of extrapolating beyond familiar questions. Count all tokens read on each path.
3. Fit learned gains on the tune subset. Select points on check. Evaluate the original development set and the adverse subset using the saved settings. Retain the selected failures. Use paired resampling by the original collection clusters. Recheck real latency using fresh queries and actual large and small model calls. Costs on precomputed scores are simulations. The diagnostic assumed time coefficients are not an empirical speed claim.

Joint acceptance requires an answer F1 and paragraph hit rate each within one percentage point of the original eight-read comparator. The stretch goal also clears that original score with no allowed drop. A gain of two versus a weak control is insufficient when a substantially faster control passes the same quality floor.
