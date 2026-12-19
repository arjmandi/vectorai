# A key, a denial and a boat

**One illustrative source.** I wrote [this fictional passage](pier.txt) and [the questions and edits](pier_story.py) after locking the [open-question protocol](qa-registered.md). Each version was encoded on its own. The reader had no access to the other version. Neither writer was given the questions. This is a demonstration with no meaningful source-level interval. It contributes no cases to the textbook or film scores.

[Try the reader](PIER-DEMO.md) · [Download the kit](pier-kit.zip) · [Answer traces](pier-results.json) · [Wording errors](pier-errors.json) · [Before](qa-pier/000-2048.json) · [After](qa-pier/001-2048.json)

> At the ferry office Nora handed the brass key to Omar.

The edited sentence reads “At the ferry office Omar handed the brass key to Nora.” Both the field and the single direct update (`once`) returned **Omar → Nora** for the recipient and **Nora → Omar** for the giver. The answer starts are 148 and 142 in zero-based WordPiece coordinates. We also swapped the gate that was opened, the number of chairs and the destination of the boat carrying an atlas.

| Question | Before | After | Field | Single update |
|---|---|---|---|---|
| Who handed over the brass key? | Nora | Omar | Both verified | Both verified |
| Who received the brass key? | Omar | Nora | Both verified | Both verified |
| Which gate did the inspector open? | east gate | west gate | Both verified | Both verified |
| Which gate did the inspector not open? | west gate | east gate | Both verified | Both verified |
| How many chairs were in the reading room? | nine | eleven | Both verified | Both verified |
| Where did the boat carrying the atlas dock? | Stone Wharf | Pine Wharf | Both verified | Both verified |

The boat is named at piece 238 and the dock answer starts at 548. Returning that answer alone cannot establish that the reader followed the chain. Two unchanged answers were also verified in both versions. Verification requires a normalized correct answer, its annotated position and all original WordPieces at that span. The uncompressed reader got 8/8 twice. The field and single update each got 8/8 twice and 6/6 changed pairs. The local scores plus public contextual lift got 5/6 pairs, predicting “seven” for “nine” at piece 458. The independently fitted residual vector quantizer got 0/6. The receipts retain all 13 methods.

## What was lost

The single update tied the best answer score and had lower relative Frobenius error. Even with correct answers, both readers reconstructed “Its paper covers had **went** soft” in place of “had **gone** soft” at piece 215. This was the only wrong piece in 666 for each reader in each version. The 48-, 112- and 224-word normalized windows were exact on 7/8, 7/8 and 3/8 respectively for both readers each time. **Zero** of the eight raw text windows were exact at each size. The uncased tokenizer also loses surface form.

| Version | Field error | Single update error | Field write / read | Single update write / read |
|---|---:|---:|---:|---:|
| Original | 2.197% | 1.898% | 5.278 / 3.567 s | 0.930 / 1.472 s |
| Edited | 2.197% | 1.898% | 5.429 / 3.572 s | 0.809 / 1.420 s |

Each record costs **2,048 B**. For the field, the header costs 32 B. The region stream costs 563 B before and 562 B after, leaving 11,624 and 11,632 sign measurements with no spare bytes. The UTF-8 originals were 3,174 and 3,175 B. The record is highly lexical. Its measurements of contextual states select among alternatives in a shared public vocabulary. See [training, assets and controls](qa-registered.md) for what is shared. The common encoder took 0.031 and 0.025 s. Reads include the eight questions. Peak process memory across the two runs reached 1,123,450,880 B for writing and 1,350,008,832 B in the reader.

## Rehearsal

[The extraction check](pier-kit.json) ran one independent reader invocation for each of ten archived records. A further question outside the eight written in advance, “What color was the cloth wrapped around the atlas?”, returned “blue” at [232, 233) from the field and single update. The rehearsal used verified local copies of the public network and tokenizer in a temporary directory. The network download itself was not tested. See [builder](make_pier.py), [reader](read_pier.py) and [replay](REPLAY.md).

## Why “gone” failed

Would exact neighbors help, or did the writer exclude the answer? The [trace](pier-diagnosis.json) from [this check](pier_diagnose.py) follows each intervention. At row 215 **even the uncompressed head** scores “went” at 0.74774 and “gone” at 0.74130. The teacher gets 665/666 lexical labels despite answering all eight questions. All three inspected records omit “gone” from the 28–29 alternatives in the chosen region. No number of steps can make it win that discrete contest. This restriction applies to the candidates. The final inverse on a continuous mixture can still return a different word.

In fact the field's discrete maximum at row 25 was “spending”, while the inverse applied to the soft output returned the correct “spent”. In the original sentence about chairs the correct “nine” remained on the list. Given perfect neighbors, the candidate “seven” violates two paid signs and “nine” violates none. Both a single update and the field recovered it without access to those perfect neighbors. This separates a recoverable context error from a failure before evolution begins.

Next test whether subtracting the bias predicted by the public encoder can correct both the initial measurements and the final public head at the same cap. Apply this to both readers outside the frozen study.
