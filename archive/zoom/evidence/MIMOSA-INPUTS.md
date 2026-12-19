# Can we read all five passages without cutting the teaching signal?

[Motivation](YARROW-VIEWS.md) · [Plan](../MIMOSA.md) · [Supervision](../MIMOSA-TEACH.md) · [Derivation](../THEORY.md#1024-reusing-the-reader-without-teaching-it-its-own-answers)

The earlier short-view candidates missed 306 legal 48-word targets on the 60 evaluation books. We are testing an alternative in which every word of five whole passages can contribute to the choice. This stage establishes what can be observed and taught. It makes no claim about improvement.

## Work that must be paid for

The input gives the question and a known book, never the right paragraph. We use its [five highest-ranked original passages](GUTEN-RETRIEVAL.md). For each question, adjacent pieces can share context but every source word belongs to exactly one core. Each actual encoder call includes the question. A window is at most 448 wordpieces including the question, both separators and the classifier. We do not shorten the source to fit that limit.

| Panel | Questions | Windows | Source-word positions | Extra positions read again | Active model tokens |
|---|---:|---:|---:|---:|---:|
| Fitting | 720 | 6,756 | 1,476,093 | 623,735 | 2,825,491 |
| Development | 480 | 4,557 | 964,913 | 419,319 | 1,930,854 |
| Evaluation | 1,800 | 16,532 | 3,476,816 | 1,506,690 | 6,931,971 |
| **Total** | **3,000** | **27,845** | **5,917,822** | **2,549,744** | **11,688,316** |

These are request-specific positions. A word can occur again for another question. The totals cover these new reads only. The original search and reranking cost, including the preparation of their index, would also be payable. We reproduced the exact question and source encodings from their slices. No empty word encoding required a placeholder. All [100 input files](../results/mimosa_inputs.csv) were independently encoded twice and reopened.

## What changes in training?

For the 24 fitting books, the exact phrase exists somewhere in the released book on 583 of 720 requests. It is among the five proposed passages on 554. On an additional 124 questions the whole alphanumeric sequence was available despite a mismatch in formatting. All 124 are in the proposed five. We fit both versions. With the extra teaching positions, 678 questions can provide a positive example. Another 29 contain a phrase elsewhere and 13 are unresolved. All 720 stay in the fit.

Only one occurrence per positive question was found in the five passages. Of the 554 exact occurrences, 28 crossed the boundary between two cores. The extended set has 32 such occurrences. The training signal continues across those boundaries using original word addresses. An exact label is never replaced by an approximate one. [Per-book counts and hashes](../results/mimosa_teaching.csv).

## What did we check on the model?

[The numerical checks](../results/mimosa_probe.csv) used three batches of up to three windows from the first fitting book. The frozen [MiniLM answer reader](https://huggingface.co/deepset/minilm-uncased-squad2) supplies hidden states at layers 6, 9 and 12 and predicted endpoint scores relative to the null answer. We average the first and last subword states at each word. The maximum absolute difference between the optimized and explicit attention implementations was 0.00001526. Running one window at a time changed values by at most 0.00001050. Masked padding replacement, a fixed repetition, and changing the other rows gave exactly zero on the compared entries. The declared numerical limit was 0.003. These are sample checks. The QA head does not load the unused pooler from the checkpoint.

## Can the frozen reader supply separate measurements for each word?

Yes. From [the 24 books](../results/mimosa_moments.csv) we collected sufficient statistics for both teaching signals at 1,476,093 owned word positions. This required 854 batches with 2,825,491 active tokens and 2,858,816 positions including padding. We used those statistics for [75 projections](../results/mimosa_compress.csv), three depths times 24 choices of a book held out and one pooled fit. The largest absolute residual in the regularized normal equations was $1.31\times 10^{-16}$ or less. That checks the linear solution only. Each book's moments and all projections matched a separate recomputation.

## What does scoring every location mean?

A source passage with $n$ words admits $k(2n-k+1)/2$ intervals of length 1 through $k=\min(n,224)$. This counts potential phrases before a display has been checked for a broken sentence, an omitted negation or a gap. It gives 242,474,580 alternatives on training books, 157,294,446 on development and 558,253,247 on the evaluation panel. The largest single question on evaluation has 2,624,931. Each question also has one empty event.

The [eight-word example](../THEORY.md#1026-which-interior-evidence-can-an-endpoint-model-reproduce) proves that a position-dependent interior field can score intervals in ways the six specified alternatives cannot reproduce. The [rational checks](../tests/test_mimosa_witness.py) avoid a numerical rank decision on a near-singular matrix. The [solver](../native/mimosa.cpp) and [training gradient checks](../tests/test_mimosa_spans.py) cover multiple occurrences, ties, extreme scores, smaller and larger length limits, and questions without answers. This numerical result motivates the [comparison of fitted readers](../MIMOSA-FIT.md).
