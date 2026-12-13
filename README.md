# Vectorai

**Could a reader ask a whole book a question, then choose how much detail to recover?** Vectorai explores whether a differential equation can represent a document and whether a second AI model can generate a gradient field that makes the document useful at several levels of detail.

[Ten potential applications](APPLICATIONS.md) · [Book study](bookfield/README.md) · [Mathematical model](bookfield/THEORY.md) · [Original design sketch](resources/book-field-design.png)

## Start with the two experiments

| Study | Question | Report | Reproduce |
|---|---|---|---|
| Books and attention | Can a reader recover relationships and words after the original book activations are removed? | [Book fields PDF](bookfield/output/Vectorai-Book-Fields.pdf) · [Offline lab](bookfield/output/Book-field-lab.html) | [Reader and tests](bookfield/REPRODUCE.md) |
| Direction fields and tides | Can a picture suggest a differential equation, and when does an equation compress a long numerical record? | [Numerical pilot PDF](output/pdf/Vectorai.pdf) · [Offline lab](output/Vectorai.html) | [Commands and results](PILOT.md) |

To use a lab, download the HTML file and open it locally in a browser. Each contains the results it displays. The two Python studies have separate installation instructions and test suites.

## How a book becomes a query

An encoder reads the book once and stores coefficients, passage addresses and any information needed to recover words. A question selects an equation with those coefficients. A trained diffusion model approximates its gradient field. A numerical solver follows the field, and a decoder turns the resulting state into evidence or tokens. The experiments also evaluate the same stored information directly to measure the contribution of the solver.

In *Alice’s Adventures in Wonderland*, the White Rabbit calls the first witness. The Hatter is the witness. One generated summary [confused the two roles](bookfield/results/narrative.csv) even with the right passage in hand. A successful representation has to preserve that distinction through the entire process.

- **Attention.** On two novels, a fitted model reduced the storage for one virtual attention layer’s half-precision key and value arrays by [factors of 34.8 and 46.7](bookfield/results/all_results.csv). These ratios apply to that layer alone. [Direct evaluation](bookfield/results/end_to_end.csv) of the fitted model was faster than the learned field.
- **Evidence.** The nonlinear field put a marked passage in the top three for [33 of 72 questions](bookfield/results/retrieval.csv). A direct weighted score reached 43. Sampling [2.51 billion velocities](bookfield/results/stress.csv) across the test set left the field score at 33.
- **Detail.** [Progressive reads](bookfield/results/scale.csv) exposed more events when the writer assigned priorities in advance. Directly reading those priorities returned the same passages. Automatic summarization through grid size alone remains an open problem.

See the [study plan](bookfield/PROTOCOL.md), [proofs and limits](bookfield/THEORY.md) and [source attribution](bookfield/legal/NOTICE.md). The [applications](APPLICATIONS.md) describe what an ideal system could do and how to test the difference.

## Where the idea began

The original project explored computer-assisted methods for solving differential equations from images. In this direction field, each arrow gives a local slope. The pale curve follows one possible solution. The [numerical pilot](PILOT.md) recovers a candidate equation from the image and tests how much precision it can support.

![Original direction field with a highlighted solution curve](resources/solution+curve+in+the+direction+field.png)
