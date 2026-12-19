# Vectorai

**Can a small system of interacting differential equations store a text well enough to answer a new question, explain the answer and recover the original words?** Vectorai tests this by encoding contextual embeddings. Attention lets positions exchange information as the equation evolves. A reader gets the serialized equation and shared models. A grader can check the answer against the text.

**Research paused at Gate 1, representation.** The writer can select different equations for different uses. On the controlled evaluation, this helped seven of ten preferences compared with a fixed equation. **None of the ten beat the strongest tested static alternative with statistical support.** The advantage of representing text through dynamics remains open. [Full results](gate1/machine/RESULTS.md)

## Round one

[**Contributions and findings**](archive/CONTRIBUTIONS.md) covers information retrieval, semantic zoom, cheaper repeated inference and adaptive computing. It also documents what the earlier equation and field experiments taught us. The boundary is the return to the three-stage inverse problem. These earlier systems often had access to passages, source addresses or stored values. Their achievements belong to the reading systems that produced them.

[470 evidence reports](archive/EVIDENCE.md) · [1,072 studies and plans](archive/STUDIES.md) · [Foundations and history](archive/HISTORY.md) · [Original decision review](archive/REVIEW.md)

The original project lives under [archive/](archive/). Its [README](archive/README.md) records the historical state. Run its relative commands from that directory. The root paths `bookfield` and `zoom` are symbolic links into the archive. They preserve the paths used by existing input checks and replay scripts without duplicating the research trees.

## Current research

| Start here | What it explains |
|---|---|
| [Hypothesis](HYPOTHESIS.md) | How a text becomes an equation, what the field does and how to read an answer |
| [Problem definitions](PROBLEM.md) | What counts as compression, evidence of useful dynamics and a faster solver |
| [Applications](APPLICATIONS.md) | Three priority acceptance tests and seven further uses |
| [Configurations](CONFIGURATIONS.md) · [JSON](configurations.json) | How the writer chooses a design and what each of the ten preferences rewards |
| [Gate 1 experiments](gate1/REPLAY.md) | Code, data preparation, checksums and scope of the paused runs |

### Evidence at the pause

| Question | Finding |
|---|---|
| Does the first coupled representation win at matched size? | [Zero of seven required comparisons passed.](gate1/REPORT.md) |
| Does full attention over evolving positions help? | [Zero of the first 14 controlled comparisons passed.](gate1/NONLOCAL-RESULTS.md) The remaining four [whole-book comparisons](gate1/FRAME.md) are unfinished. |
| Can the writer preserve rare changes? | [25 → 4,032 of 4,032 changed pairs](gate1/EXCEPTION-RESULTS.md) with both answers and evidence on highly repetitive controlled texts. Linear and direct nonlinear readers tied after receiving the same local corrections. |
| Does the intended use help? | On [135 held collections](gate1/machine/RESULTS.md), the semantic zoom choice raised verified answers from 1,816 to 2,073 of 13,500. A fixed direct design reached 2,082. These are story questions, separate from the three word-budget tests. |

Gate 2 concerns the need to integrate the fitted equation. Gate 3 concerns learned multiresolution fields. Both remain contingent on the representation result. No full application or general state-of-the-art win is established.

### Inspect the work offline

Open the [embedding example](gate1/output/Vectorai-Embeddings.html) or extract the [portable writer](gate1/output/Vectorai-Writer.zip) and follow its [instructions](gate1/KIT.md). The kit expects the specific trained projection of English story embeddings. Its generated words are predictions and can be wrong. The [research replay](gate1/REPLAY.md) describes the larger environment and inputs separately.
