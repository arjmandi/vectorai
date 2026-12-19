# Scoring the new sentences

[Plan](JONQUIL.md) · [Prior numerical checks](MYRTLE-CHECK.md)

Use the original ordinary and joint adapters, their existing selected weights and the same 16-example sorted batches. For each of the 1,110 development and 7,240 test requests the inputs carry only the single passage view and the original question. No display number, target or order of versions enters inference. Log each new sequence once per model. The same text reused within a request was already checked against its earlier visible input. Match every original request at zero words and at 224, as well as each duplicate on intermediate screens. A model always sees the full question.

For each model and split independently select 128 old inputs at equally spaced ranks after sorting by length. Run their original entire batches again and require bitwise agreement on these inputs. Also choose 128 new sequences spanning lengths, group eight at a time, and pad to 512 positions. Record maximum logit distance and all changes in preferred class. Confirm changes are covered by twice the discrepancy using the original margin. These are sensitivity checks, not permission to change individual logits. Freeze every new numerical output and re-evaluate it in a separate process.

All reported timings of this stage cover only new numerical calls. For an independent display policy the full counts are already recorded in the split-specific inputs, including the cost of the empty question and full view. The extra computation for debugging paraphrases, testing pads and overlapping choices does not imply any service saving.
