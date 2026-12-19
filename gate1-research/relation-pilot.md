# A publisher with the right location and the wrong name

**One development collection.** [Design](relation-plan.md) · [Trial](relation_pilot.py) · [Scores](relation-pilot.json) · [Mistake audit](relation-error.json)

The reader receives a single 2,048-byte packet and the question “The publisher that published The Case of the Late Pig is what?” It finds exactly the annotated positions 62 through 67, but reads **Hodder & Stalfton** in place of **Hodder & Stoughton**. The first changed piece, at 66, is “alf” in place of “ough”. The independent reader gets this question right. It loses a different relationship by changing “Verbotene Liebe” to “Verbotene Wittbe”.

The same 4,689 UTF-8 bytes give 1,275 cased positions and 45 questions, including repeated questions. Encode with the same three-block 768-channel target as the [recurrence study](turn-registered.md). Repeat the six alternatives per reader and the [70% correction](confidence.md) before sign measurement. The [extended record](relation_wire.py) admits longer documents. Check all restored states and predictions in [a separate reader](relation_isolate.py). Each packet contains a 32-byte header, 1,220 bytes of ordered regions and 6,368 individual signs, no padding. Every question scans the reconstructed sequence using the frozen QA head. No reader gets the source boundaries.

| Method | Centered error | Correct positions | Verified of 45 | Raw 48 / 112 / 224 | Write s | Read s |
|---|---:|---:|---:|---:|---:|---:|
| Uncompressed | 0% | 1,275 | 30 | 30 / 30 / 30 | — | 42.83 |
| Independent | 27.181% | 1,195 | 28 | 0 / 0 / 0 | 3.44 | 40.26 |
| One update | 25.014% | 1,221 | 27 | 0 / 0 / 0 | 3.43 | 40.56 |
| Six updates | 24.323% | 1,218 | 27 | 0 / 0 / 0 | 3.73 | 42.73 |
| Recurrence ODE | 24.315% | 1,218 | 27 | 0 / 0 / 0 | 6.43 | 42.71 |

The 0.008-point state advantage over six updates comes with a loss of one verified answer against the best observed direct method. No uncertainty estimate from one record. Timing includes shared preprocessing for each fit and all questions for each read. Process peaks were 1,405,288,448 B at write and 1,549,303,808 B at read. Wall times reflect concurrent work.

## Where the signs fail

The ODE made 56 preliminary mistakes and 57 final mistakes after the contextual lift and readout. Across the 1,275 positions, every required direction was in its paid region. Of the 56 preliminary mistakes, 11 disagreed with a measured sign at the true public center. **45 agreed with all the signs** but at least one other direction also agreed. There were 34 mistakes on directions used once, eight at sites with no other occurrence of the whole region. These last two counts overlap. A zero or unique sign match is no general bound on decoding. The tests apply to the shared prototype response and other positions can carry evidence.

For “ough” the five signs were all positive. All five true signed margins were positive too, ranging from 0.1641 to 1.8232. The posterior put 48.07% on “alf”, 27.73% on “arr” and 23.94% on “ough”. Six direct updates gave the same ranking. None of those tests ask whether the surrounding pieces make a plausible spelling. [Audit code](relation_error.py).

Next distinguish missing linguistic context from insufficient independent measurements. A context model should put more mass on the true word than an equally calibrated frequency model. It must also beat direct context updates after separate fits. If they tie, retain any improvement in sign measurement and test a different interaction.
