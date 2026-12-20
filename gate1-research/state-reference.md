# Can we recover words faithfully even from exact states?

**The frozen projection lost 56 of 6,400 pieces on uncompressed inputs. A second check recovered all 56. The neural head failed every binding question even on uncompressed wording.** This is a reader diagnosis on the same five seen sources and their four independently encoded orders. It carries no credit for compression, dynamics or population transfer.

[Original CPU projection and raw reference](contrast-teacher.json) · [Second projection](state-teacher.json) · [Checks and intervals](state-reference.json) · [Source code](state_teacher.py)

| Information and projection | Correct pieces / 6,400 | Binding / 40 | Neural QA / 40 | Nested 48, 112 and 224 words / 40 |
|---|---:|---:|---:|---:|
| Full states, contextual shortlist | 6,344 | 40 | 0 | 32, 32, 20 |
| Full states, forward-checked proposal | 6,400 | 40 | 0 | 40, 40, 32 |
| Actual wording, reference only | 6,400 | 40 | 0 | 40, 40, 32 |

The original projection lost “complication” at piece zero on all four versions of source 1. On source 2 it misread 13 pieces per version, including parts of curly quotes. Those eight documents explain all 56 misses. Eight questions still lack 224 words even with the true text. Their denominators stay fixed. In 10,000 paired resamples of the five quartets, the piece gain was 0.875 points [0, 2.500], simultaneous [0, 3.250] over six outcomes. The 224-word gain was 30 points [0, 70], simultaneous [0, 80]. This sample is too small to separate a population improvement from zero. The [binding questions](scope-data.md) ask for an immediately preceding word. A public neural span model trained for extractive QA is a poor match here.

## A check the reader can perform

Let $X$ be **the states supplied to the reader**, $p(X)$ the original lexical prediction and $E$ the shared three blocks. Take the [adjoint and prefix search](front.md), using $X$ as the target and $p(X)$ as the starting proposal. Its interface receives no original document, hidden witness, first choices, answer or question. The [new projection](state_head.py) accepts a change only if the new public vectors reproduce $X$ with exactly zero computed squared error and the original vectors had positive error. It repeats the forward pass to check the residual. Keep the original result in all other cases.

By construction this rule cannot increase $\|E(\hat v)-X\|_F^2$ in the checked arithmetic. This says nothing by itself about the error against an unavailable target $H$ or the original words. Distinct inputs could yield the same state. A perfect inverse of a damaged reconstruction can faithfully recover a mistaken word. On these full states the [independent grader](state_reference.py) found the same pieces, both sets of responses and all windows as the actual wording on 20/20 documents.

The revised lexical projection took 24.64 s over the 20 cases, including 88 initial and trial forward calls, eight adjoints and one final check per case. Whole process peak RSS reached 1,495,482,368 bytes. No weights changed. The next comparison passes reconstructed states through both word projections in the same [isolated worker](state_reader.py). Hold the bytes, reconstructed state and prompts fixed. Keep these exploratory scores separate from the locked protocols.
