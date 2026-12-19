# Can training on legal answers make a last message more useful?

[Last messages](POPLAR.md) · [Earlier training targets](PINE.md) · [A different test of word overlap](evidence/PLUM.md)

The earlier reader learns where a quotation might begin and end separately, yet it can return only an ordered pair of retained endpoints at most thirty original wordpieces apart in inclusive length. Sometimes it can recover most of a missing answer with a nearby quotation. Test a training signal that assigns credit directly to valid intervals. Use overlap of original wordpiece positions as an inexpensive substitute for human word overlap in training. Grade on the actual answers.

## Matched interventions

Use the previously adapted reader as the starting point. Keep the embeddings and selector fixed. Give every variant the same question and passage pairs as the adaptation, the same order, a single additional epoch and the same positions. All training and primary evaluation use the forecast of influence with heat diffusion and the final transmissions at both cuts. Use batches of 32 sorted by input length with light noise, shuffled across four training blocks. Shuffle a repeated list of passage fractions 1/8, 1/4, 1/4, 5/16, 5/16, 3/8, 7/16 and 1/2. Keep the warm-up and decay of the previous AdamW optimizer, now at a peak step size of $6\times10^{-6}$. Keep the final weights independently of development results.

1. The prior adapted reader with the new messages and no further training measures the starting point.
2. The control continues the earlier objective on the new inputs.
3. The proposal adds one quarter of a joint interval loss to that same objective. It includes a cross-entropy against the full teacher on legal spans and the null, plus $0.6$ times one minus expected positional F1 against the first available human interval. Use score sums and a common temperature of 1.35 for teacher and student. Compute the teacher mass on all original valid intervals and the null first. **Do not renormalize it** after restricting to the retained positions in the cross-entropy. The student's probability law is normalized over retained legal spans plus null. For a known negative passage, the null alone has utility one. For a positive missing its annotation there is no utility term. A positive whose human endpoint was removed can still score from a nearby interval. Keep the original hard endpoint targets and score penalties in both fits.

No test labels, true endpoint forecasts or full attention histories may enter the deployed reader. Training targets for source passages use original wordpiece boundaries whenever the entire annotation is visible in the model's original input. The loss is a surrogate. A sampled answer, a marginal mode and a phrase chosen to maximize expected overlap need not coincide. The deployed decision rule stays fixed throughout.

## Check

Validate the softmax and all masks against a small exhaustive reference. Test the optimum of the unrestricted probability loss and show what the solution can do when some high-utility answers have zero teacher mass. Keep null competition explicit. Run a small pilot for each fit before the full one. Report the two training bills.

Use the same 1,024 development questions from each of the two earlier sets, each with a known passage and an alternative. Include the same full reader and the adapted reader with no further training. Compare all six earlier fractions and the unshortened models. For the two new fits include immediate removal at one quarter to check whether the message effect survives. Score sealed requests. Report the earlier full-reader quality and cost screens, including padded arithmetic. Require a strictly positive lower endpoint for **both** contrasts of the proposed quarter reader against its starting point and the additional-training control on answer F1 in 10,000 paired article resamples of the second group. These are familiar development articles. Even a pass calls for independent evidence, open retrieval and measured service time.
