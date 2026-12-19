# Does the evidence inside the quotation help?

[Inputs and counts](MIMOSA-INPUTS.md) · [Scoring rules](../MIMOSA-SPANS.md) · [Fitting plan](../MIMOSA-FIT.md) · [Selection plan](../MIMOSA-CHOICE.md) · [Display plan](../MIMOSA-VIEWS.md)

**Training result.** Context inside an interval changes which scores are possible. A simpler competitor had the lowest final training loss in both experiments. Training is insufficient to say which reader will show a better answer. All 16 readers advance to development. We keep the original primary reader with an oriented interior field and the extra aligned training positions.

## What did we give the reader?

A request specifies a book and a question. The search step ranks the existing passages. We take its top five without adding the marked source. For each passage every word gets a row of 113 numbers. They include 33 estimates from the three depths of the frozen answer reader, two of its original question-answering logits, 24 text and position signals, and 54 local differences or neighboring averages. Every passage also gets 31 numbers. Those include the nine frozen search ranks, length, question-word matching and pooled evidence within that passage. The [features](../src/mimosa_features.py) use the book's text and the current request. Rarity uses the whole book. Neighbors stop at the current passage.

A 32-unit network [predicts](../src/mimosa_fit.py) start, end and two interior signals. Each saved state has 4,277 scalar slots, including the zero or inactive parameters of the simpler alternatives. This excludes the frozen reader, projection maps, feature scaling and search. For a single question an interval receives a passage offset, a length adjustment and a score from its own words. Empty has score zero. The [integral and counterexample](../THEORY.md#1026-which-interior-evidence-can-an-endpoint-model-reproduce) distinguish what can be represented. Direct prefix sums have an identical value.

## What did training involve?

All [24 book inputs](../results/mimosa_train.csv) were projected twice and matched. Every projection for a training book excludes it from the projection fit. The 1,476,093 owned word positions correspond to 200,751,720 bytes of half-precision training inputs on disk including array headers. The largest absolute change from writing half precision was below 0.000488 on the projection features and at most 0.00390625 on QA logits. The final network uses float32, with float64 interval calculations. The frozen states are specific to these requests. A future query will pay to compute its own observations. They are never a reusable answer cache in a service comparison.

| Teaching signal | Training requests | One usable training interval | Empty target | Interval alternatives per pass |
|---|---:|---:|---:|---:|
| [Literal](../results/mimosa_training_raw.csv) | 720 | 554 | 166 | 242,474,580 |
| [Literal plus aligned](../results/mimosa_training_aligned.csv) | 720 | 678 | 42 | 242,474,580 |

The 124 extra training intervals match after lexical alignment. Their wording can differ from the original annotation. All positive training intervals fit within 224 words. No training label replaces a missing source at inference. The seven joint objectives each normalize the entire set of legal positions plus an empty event per question. Independent boundary training uses two separate normalizers on single-word addresses. Each model saw 12 passes through the same training books. Reprocessing an interval creates no new independent item.

| Model | Literal loss, pass 12 | Extended loss, pass 12 |
|---|---:|---:|
| Endpoints | 2.894 | 3.032 |
| Conditioned endpoints | **2.813** | **2.958** |
| Average | 2.873 | 3.040 |
| Two parts | 2.823 | 2.965 |
| Additive | 2.843 | 3.005 |
| Scaled | 2.857 | 3.016 |
| Oriented transport | 2.835 | 3.000 |

Values are per-question natural-log losses averaged through the specified training pass, with weights changing after each book. Compare within a column. Independent boundary losses of 4.227 and 4.241 add two different terms. Their corresponding pair distributions are evaluated under the common criterion on development. The [literal](../results/mimosa_losses_raw.csv) and [extended](../results/mimosa_losses_aligned.csv) logs preserve every pass. Gradient-norm clipping occurred on 1,580 and 1,160 of the respective 2,304 book updates. This level of clipping matters to interpretation. The experiments compare the fixed training procedure and say little about the best achievable fit in any one family.

## Why evaluate the entire field?

Two individually unlikely word intervals may fall inside the same sentence. Their combined probability can justify displaying it. We [transfer](../src/mimosa_closure.py) the probability of every interval to its smallest legal enclosure and then compare with earlier truncation at 16 and 1,024 intervals. An independent check [integrates the original probabilities again](../src/mimosa_views.py) on the visible source runs, including intervals that had no vote in planning. Only the exact words seen can earn a hit. For small inputs we also check the optimizer against every possible subset of displayed words and all legal sequences of such subsets.

There is a limit to what preserving an earlier display can accomplish. An independent reader with exact conditional probabilities and the same feasible screens at a given width can already choose the best expected answer at that width. [The proof and approximation bounds](../THEORY.md#1027-when-should-nesting-improve-a-quotation) explain why improved probability estimates, a benefit across successive screens, and an isolated win on a sampled book need separate measurements. The original three win criteria remain in force.

## What reproduced?

New processes refit all 16 models from the same raw observations in the same book order. The 48 saved sets of parameters and both scaling transforms matched their [literal](../results/mimosa_models_raw.csv) and [aligned](../results/mimosa_models_aligned.csv) digests. The 192 training-pass records matched too. This tests deterministic replay. It does not measure variation across training seeds.
