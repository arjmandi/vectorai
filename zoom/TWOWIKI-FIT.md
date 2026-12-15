# Freeze the public development evaluation

No development questions, predictions or labels from either release have been inspected for this study. Both public development files are present in downloaded archives. An earlier paper and its published summary scores are known. This is a local prospective record with hashes, not an independent registration.

[Problem and ambitions](TWOWIKI.md) · [Release comparison](TWOWIKI-VERSIONS.md) · [Frozen control rule](TWOWIKI-CONTROL.md) · [Selected settings](output/twowiki.json) · [All training choices](results/twowiki_selected.csv) · [Quotation contract](COORDINATES.md)

## Primary model and controls

Keep the original April development set as primary, with **every** reference included. The second version is supplementary. The primary evidence prediction is `learned/full/combo` as defined in the control plan, with transition weight 0.75, title gap 2 and extra-sentence threshold 1. Return no out-of-range position. The one available sentence in a single-line article is compulsory. The rule is identical for both editions, except for the learned coefficients outlined in the control plan.

| 8,335 held-out training questions | Title exact | Sentence exact | Support F1 |
|---|---:|---:|---:|
| April full | 99.76% | 94.49% | 97.38% |
| December full | 99.76% | 97.52% | 98.77% |
| April full, remove article table | same | 93.77% | 97.05% |
| December full, remove article table | same | 97.04% | 98.60% |

The April result still falls below the stated 95% and 98% goals. Do not select December as primary. The ungated link model reached 99.80% title match on the control partition. Keep the two-point gate. Use the same threshold for the simpler direct rule. For the article ablation choose the highest prior scores with the same count rule. Use the same combined conditional predictor after both article decisions. Additional title-specific diagnostics may compare the name graph, prior threshold, uncorrected count, no threshold on transition use and the separate and conditional marginal policies. Evaluate the original Beam Retrieval results only where an id and position convention can be established. A saved ranking cannot establish a speed ratio.

## Adaptive evaluation

Use the quick title policy, then the joint policy at its 10% training allowance as fixed in the [control plan](TWOWIKI-CONTROL.md). Fees are 0.00020 on April and 0.00005 on December. Charge the real work on each new question. No rescaling to achieve a targeted test fraction. Compare this primary adaptive method with the same title policy using the complete reader, the initial reader alone, skipping one-line sources, reviewing only inconsistent or new examples, the other five families and the low setting. These controls have access to the same candidate articles as the proposed policy. Include the simplest term model without an article table. No comparison can characterize the initial model as a free cache. It also learns from labeled data.

For a matched-work fixed control, allow any static subset of candidate slots to receive review, sorted by article hash, with a different subset at each of the two predicted counts. Include all 4 × 16 combinations. Mix any two by a query-independent coin. Construct the upper boundary of mean exact accuracy versus expected number of *second-reader sentences* using the public labels for this oracle only. Compare the joint rule at its own achieved work. Charge neural calls, overhead and word counts separately wherever applicable. The allocation model may use labels in training and never in the request. This volume control measures corrected addresses per review. A time win requires a separate timed service.

Primary paired questions on April concern the change in exact support accuracy of the full reader against (1) prior-only title selection, (2) removal of the per-article table, (3) the simple lexical specialist without the table, and the change for adaptive reading against (4) full review with the same quick titles, (5) no review, (6) the fixed oracle at the same volume, (7) the direct estimated risk policy and (8) the direct margin policy. Add (9) adaptive minus full support F1. Require one-sided losses of less than one percentage point on both full comparisons and a positive gain on the fixed-volume comparison to justify that limited quality claim. Report paired 95% intervals with adjustment across these nine, and separate nominal results. Use the exact finite panel as observed. For sensitivity group questions connected through shared marked article titles into components and resample those components. Report their size distribution and also question-level uncertainty. Recompute the fixed boundary in the resamples where practical. Show sizes of repeated question strata and exposure to earlier labeled article-role pairs. These intervals cannot cover selection, templates, training uncertainty or unseen domains. Treat all other comparisons, including every December comparison, as exploratory.

## Timing

Use the first 10,000 distinct normalized questions in digest order or every distinct question if fewer. Run local CPU inference in blocks. Clear application-level text feature caches between methods, rotate or randomize order by group and perform at least two passes on April. Time sorting the candidate articles by content, all scorers and decisions, and serialization of the predicted support addresses. Omit grading and downloading, record setup and stored model sizes separately. Do not include an answer model. Count the teacher, the same computation skipping trivial one-line articles, faster fixed controls, alternative adaptive policies and the strongest full reader. Report measured operating points with time and evidence quality rather than treating an untimed, interpolated curve as a clock. Do not assert lower costs against published systems without matched observations.
