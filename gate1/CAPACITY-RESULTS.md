# A 1,024-byte equation for 3,780 statements

**The hypothesis works on a deliberately structured source.** With 62 selected spatial modes and 24 channels, the equation recovered 39,648 of 40,320 answers together with their exact evidence across 16 synthetic collections. The same writer at the same rate recovered **2,667** after randomly reordering the scenes within each collection. The 91.72-point difference has a paired 95% interval of [89.54, 93.46]. This is evidence for reusing a predictable structure. A direct spectral projection and a specialized static code can exploit that same structure.

## What was in one collection

Each collection had 420 different nine-sentence scenes with six questions each. Four cycles of lengths 4, 3, 5 and 7 controlled people, objects, locations with denials, and surface phrasing. There were 60 different underlying sequences of facts and 200–212 distinct sentences in each collection. Thus 3,780 positions did not represent 3,780 independent innovations. The [construction and dimension calculation](CAPACITY.md) explain why additive variation on this grid can fit in at most 144 real spatial modes. Contextual embeddings can depart from exact additivity.

The writer looked at the supplied embeddings and selected global spatial patterns using the predicted wording, fact, polarity, state and scale signals. It then fitted the [coupled nonlinear equation](INVERSE.md). Its reader received a 32-byte header and the spatial coefficients, with no text, token IDs, raw hidden arrays or question-dependent facts. The 62 modes cost 16 bytes each, including their locations and scales. The text averaged 111,750 UTF-8 bytes. The 1,024-byte record is 0.916% of that size. The shared observers add 5,128 bytes for the fact readout and 83,602 for the word readout. The MiniLM encoder and the 307,708-byte projection are writer costs. These ratios characterize lossy records.

## What another 512 bytes bought

| Bytes per collection | Global modes | Exact facts | Whole statements word for word | Answers with exact evidence |
|---:|---:|---:|---:|---:|
| 512 | 30 | 30.37% | 16.63% | 28.12% |
| 1,024 | 62 | 96.28% | 44.39% | 98.33% |
| 1,536 | 94 | 100% | 76.15% | 100% |
| 2,048 | 126 | 100% | 82.80% | 100% |
| 2,336 | 144 | 100% | 83.02% | 100% |

At 1,024 bytes each of 540, 1,080, 2,160 and 3,780 statements passed the predeclared 90% floors for facts and evidence-backed answers. The last point was the largest tested. No reordered length met both floors with this ODE. On the independent-scene control, just 0.67% of answers had complete evidence at 1,024 bytes. These results rule out converting the attractive structured-source ratio into a claim about arbitrary books.

## Where the gain comes from

At 1,024 bytes the direct map using the same spatial selection got 98.28% of verified answers, and the linear map got 98.22%. The paired ODE gain over the direct map was +0.052 points [0.000, 0.156]. A positive lower bound was required. The specialized field-by-field static code got 100% even at 512 bytes. It stores attribute patterns and uses an 8,146-byte training-only dictionary. At 1,024 bytes it recovered 22.42% of statements word for word. The ODE retained considerably more surface language, yet still lost most complete sentences.

At 2,048 bytes the ODE's relative state error was 10.99%. The strongest static error was 10.73%. All three spectral models reached 100% verified answers. The best complete wording rate was the state-prioritized linear method at 83.93%, ahead of the zoom ODE by 1.13 points [0.26, 2.60]. The dynamic system did respond to changing the coupling. On the first structured replicate, deleting pooled attention after fitting changed 309 decoded statements but zero typed facts. Its independent numerical accuracy check changed neither. This distinction matters when comparing difficult integration with meaningful computation.

## Why the first solution was unsafe for memory

At the 2,048-byte cap the writer handled ordinary rewordings with both answers and evidence preserved in all 40,320 pairs. But after reversing the donor, the two denials and the carriers in one scene in ten, it still reported the dominant pattern. Its 90.05% overall verified accuracy included just **25 of the 4,032 changed cases** correct on both sides. The period-sensitive static code recovered all 4,032. This failure motivated [a new allocation for local exceptions](EXCEPTIONS.md).

[Inputs and counts](results/phase-inputs.csv) · [Fitting rules](PHASE-FIT.md) · [Outcomes](results/phase-outcomes.csv) · [Rates](results/phase-summary.csv) · [Paired uncertainty](results/phase-comparisons.csv) · [Capacity](results/phase-capacity.csv) · [Edit pairs](results/phase-edits.csv) · [Numerical checks](results/phase-audit.csv)
