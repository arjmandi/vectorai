# What Vectorai can do today

**15 December 2026 · Research checkpoint**  
[Try two levels of the same question](output/Vectorai-Zoom.html) · [Explore a learned field](output/Vectorai-Field.html) · [Try your own sentence](output/Vectorai-Quotations.html) · [Two-page PDF](output/pdf/Vectorai-Checkpoint.pdf) · [Full research PDF](output/pdf/Vectorai-Research.pdf) · [Results and remaining questions](STATUS.md) · [Mechanism](README.md#1--what-is-actually-encoded) · [Evaluation criteria](PROTOCOL.md)

A reader can move from a claim to its supporting passages and then to the original pages without running the original model again. We have demonstrated this on complete books. **We have yet to demonstrate that one AI-generated field replaces the book or that a higher numerical resolution reliably gives a better answer.**

[How the design works](DESIGN.md) explains what the equation stores, where the second AI enters, why increasing resolution eventually stops helping and how many requests justify the cost. The [local guide](CATALOG.md) shows how to prepare your own book without a model download.

## What we built

1. **Write once.** Keep reversible text and source positions. Predict importance and links between pieces. We also [tested representations of actual transformer attention](../bookfield/README.md). Their weights alone cannot recover the words.
2. **Ask a new question.** A model estimates which sources matter and which extra reads could change the answer. One equation accumulates credit for each passage. Another models how finding one source directs us to its partner. Where a direct solution exists, we compare it with drawing or sampling the field.
3. **Zoom on that answer.** Spend a reading budget on linked excerpts. Expand them without deleting previous evidence. Changing the word allowance, refining the numerical solution and asking the model for another observation are three distinct operations.

## Where the evidence is strongest

| Goal | What worked | What still fails |
|---|---|---|
| **Semantic zoom** | [Across 19 novels](evidence/WINDOWS.md), at 4,096 words, linked excerpts recovered all required paragraphs on 54.27% of questions averaged by book. Even a single window chosen with the answer key could reach only 33.25%. | The linked view found all four sources on just 12.06% of the four-source cases. An important exception can be the last thing we find. |
| **Drastically cheaper repeated inference** | [10,000 distinct questions](evidence/SURVEY.md) took 93.21 seconds including index construction versus 283.82 for eight checks each. Answer F1 changed by +0.05 points. | The closest measured alternative took 94.51 seconds and matched the full reader four more times. The goal is **2× against the cheapest competitive alternative**. |
| **Adaptive computation** | On [12,576 questions](TWOWIKI-FIT.md), the adaptive reader reviewed 23,770 of 152,883 sentences. Exact evidence was 88.64%, versus 87.27% for the [best mixture of static plans](results/twowiki_apr_effects.csv) at equal review volume. | A simpler estimate of error achieved 88.70%. The highest-accuracy primary reader achieved 88.98%, short of the 95% target. |

**When is the field precise enough?** On [10,901 forum searches](evidence/HARMONIC.md), an adaptive calculation took 0.337 seconds versus 0.784 to solve all prices exactly. A separate 7.7-second integer check proved the same passages would be bought in all 223 batches. The proof covers the purchase rule. A much cheaper probability rule still matched retrieval quality.

**Does zoom improve the answer?** On [228 fresh questions about 19 novels](evidence/TURN.md), asking for concise answers increased F1 from 20.45 to 30.19 for the same passages. The selected additions beat length-matched replacements by 4.03 points. Expanding from 256 to 1,536 words gained 3.19 points with an adjusted interval from −0.27 to +6.87. We cannot yet promise a better answer each time someone zooms in.

These are separate experiments. The hardest comparison is with a well-tuned alternative given the same inputs. We cannot claim a general state-of-the-art win.

**Can we detect when information is missing?** [With unfamiliar relationships](evidence/ABSENCE.md), our answer model reached 66.06 F1, above the [published 58.9](https://aclanthology.org/2023.eacl-main.224.pdf#page=7). A simpler model on the identical inputs tied it at 66.05. A reusable article model fell to 38.50. At half the token-layer work, [adaptive depth](evidence/EXITS.md) beat the best fixed mixture by 6.25 points and still fell 6.45 below the full model. The gap between a reusable memory and reading the source with the question is the pressing scientific problem.

**Can we answer a different question with the same evidence?** Across [11,277 edited requests](evidence/INTENT.md) outside our diagnostic sample, the new reader reached 90.40% exact on a fresh read and 92.58% when it could reuse a compatible earlier quotation. A simpler model with the same privileges reached 92.34%. In the original task the [complete linked answer](evidence/PREDICATES.md) matched the answer, all supporting sentences and claims together 83.65% of the time. This is a specialized 34-relation setting. The major gain came from identifying what fact a user is asking for.

**Did the mathematics improve what the book remembers?** On [four novels](evidence/RAYS.md), learning attention responses and their rates of change reduced error in the difference between books from 13.02% to 10.70% at ordinary strength. Doubling query strength reversed the advantage. Choosing a book by attention mass failed even with the original keys.

**Can we retrieve evidence without rereading the book's original embeddings?** A [compact passage function](evidence/WIDTHS.md) stored 26.20 MB in place of 412.57 MB of value vectors across four books, including the shared dictionary. The original and compact functions each found a complete set in eight passages for 140 of 406 questions. Six gained complete evidence and six lost it. The adjusted interval still allows a loss greater than a point. An earlier trained reranker found 163. A fresh question needs its own encoder and exact quotation still needs the source.

## What should change first?

1. **Science.** Predict whether another passage will complete or contradict an answer. Test against human references. Agreement with a full reader can preserve its errors.
2. **Architecture.** Retain exact source coordinates, show linked evidence together and explicitly represent what is missing. Give the reader an option to spend more on that gap.
3. **Engineering.** Count index writes, new questions, first answers and subsequent zoom changes separately. Use the simplest policy that preserves quality on difficult cases.

**Recommendation.** Continue with a verifiable reader for actual books and collections. Make the next release contingent on finding the missing evidence and preserving difficult answers at lower total cost. A visually convincing field alone would not meet either test.
