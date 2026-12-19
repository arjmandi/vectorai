# Can words near a quotation tell us when to read?

[Which decision matters most?](evidence/LEVER.md) · [Why new information is necessary for the old rule](evidence/SWEEP.md) · [Earlier reader](evidence/TILT.md) · [Endpoint features](APERTURE.md) · [Targets](PROTOCOL.md)

## A hypothesis about the first read

A cheap locator proposes a quotation from each of eight candidate paragraphs. Its confidence can be high even when the paragraph uses the right vocabulary to discuss something else. Ask whether **the question's words gather around the quotation**. For example, a date that sits next to the named event may have better support than a date in an unrelated sentence. The test seeks an inexpensive sign of a good answer before asking a second model to verify it. This is a new piece of observable information relative to the earlier stopping rules. Those saw retrieval scores and features of the proposed spans, including first and last token, but not the full pattern of local matches.

Use the existing question tokens and the stored passage tokens. Give each distinct query token a source wherever it appears. Propagate its value to either side by exponential decay over the number of token positions. At another occurrence reset the value to one. Each side gives a separate estimate of how strongly that word supports the quotation. A matching word inside the answer can mean that the proposed answer simply repeats part of the question. Keep this event separate. Compute the field at the two edges by nearest-occurrence distances. Test against a direct scan, with several length scales and against ordinary fixed windows. Count model, feature and storage work separately.

## Estimation

The earlier controller trained on 3,072 questions from the tuning articles. We can make a cheap source and quotation label for **all 9,792** questions in those articles using the existing archived retrieval and proposals. No new complete verifier observations are available for the extra 6,720. Use all of them for the free estimates and retain the original 3,072 paid records for the paid estimates. Keep the 3,072 separate design questions, three evaluation collections, SQuAD development, and AdversarialQA completely outside these fits. The base encoder, locator and readers are frozen.

Fit four estimates using CatBoost with the same 192 rounds, depth five, shrinkage 0.08, 64 borders and regularization four as the earlier address model. Use one fixed seed per target, one thread and cross-entropy with fractional supervision where applicable. Evaluate the following observations.

1. Before paying, estimate each location's probability of being the source. It is possible that the correct source is missing. Do not infer the correct source from any identifier.
2. On cases where the free leader is the source, predict its F1 shortfall from one. The training observation for each case is the actual quoted source substring. This estimate asks how much a perfect quotation could improve on it.
3. On the paid training subset, given the same condition, estimate the positive part of the difference between the full reply at that source and the free proposal. This asks specifically whether a full read could repair it.
4. Predict the chance that a candidate is the correct source **after paying for that candidate**, given the additional measured response. Neither the observation of a competing paid reply nor any answer label is an input.

Use the original numerical views on the 3,072 questions and the same views enlarged to the full 9,792 where possible. Then compare a lexical summary, the summary plus three rectangular windows, and the summary plus three exponential fields. The windows and fields use the same local statistics and the same distances of 4, 16 and 64 tokens. Use one model per target and input type, reusing duplicate fits. Keep the fitted weights and all text and observations private. Collect sizes, times, reload agreement and fingerprints. Check the original subset against the cheap data rebuilt independently of the training archive.

## What would count as success?

First measure the four mean squared errors, their changes under paired resampling by article and the time and space for preparing the new observations. For a conditional predictor, report the actual group size. The primary comparison for the field is the shortfall error relative to matched fixed windows. Also compare the fraction of total observed positive repair in the lowest predicted quarter of free leaders. Equal probabilities follow the original question order for this diagnostic. These are exploratory design results. Measure, on these same design questions, which methods lower the cost of protecting the four outcomes. Even a very good average forecast could miss the difficult group.

Set a separate plan for converting predictions into decisions and register it before running any of the new methods on the five previously assessed collections. Keep the first-decision estimate, paid stopping estimate and final answer choice distinct. Compare against direct alternatives sharing the new features and keep the original price study as a baseline. No claim of faster inference follows from a reduction in forecast error or in replayed purchases.
