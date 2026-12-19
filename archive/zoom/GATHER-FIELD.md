# Can we isolate the information in joint word locations?

[Training decision](GATHER.md) · [Earlier lexical comparison](evidence/NEARBY.md) · [Cost of a single wrong address](evidence/IRIS.md)

## Read the same vectors four ways

The first projection pass has been seen on the 2,048 tuning questions only. Retain the original checkpoint rule. Quantize each normalized document vector by rounding $127v$ to signed bytes. Normalize on reconstruction. Leave query vectors and their importances in single precision. For routing expose the eight document addresses and the candidate data of the previous bag-of-words comparison. Preserve the existing candidate lists for all methods. Add one of the following views.

1. Independent similarities summarize the maximum of each query token, match concentration and entropy. These features remain unchanged if we permute a document's token vectors.
2. Use the same summaries and place the entire vote of each query token at its strongest match. Add pairwise proximity using exponential decay.
3. Instead distribute each vote according to the softmax of 24 times its cosine similarity. Add proximity using a fixed radius.
4. **Primary field.** Use the same soft distribution and measure proximity with exponential decay, solving for contributions from each side. In each of the last three views use scales 4, 16 and 64.

At each scale compute the normalized proximity between distinct query tokens, the same quantity relative to uniform independent locations, minimum, maximum and weighted standard deviation across query tokens considering the proximity of the other tokens, peak total support and support at the initial proposed quotation. When only one token has weight, set pairwise contributions, including the comparison to uniform, to zero. Test the response at its original positions and the gradient against a direct dense calculation. Measure differences introduced by quantization and the result of reordering positions.

## Compare the forecasts

For each view add candidate, candidate-minus-locator and candidate-minus-maximum features to the previous lexical model. Fit the same CatBoost design using 9,792 tuning questions for the source prediction and the shortfall on that source. Use only its 3,072 recorded examples for post-read prediction, training on one reply at a time. Include the old bag model, and compare the uncalibrated sum of weighted maximum similarities alone and the original retrieval list for source selection. Source estimation is the main test. Condition the shortfall on a correct original proposal as before. Give no verifier observations to the first model. Fit no decisions on the design or evaluation panels.

Measure source accuracy, negative log loss, mean squared error, rank among the eight, accuracy in the two difficult groups and the answer F1 of a single full read at the new first address. The primary comparison is the field against the previous bag model and against the same vectors without joint positions. A positive contribution over the bag may come entirely from the additional projection or the extra training. Compare the three joint views at matched feature count. Resample articles together 20,000 times and preserve group membership. Report the 3,072 design questions and both established evaluation sets separately. Do not equate any of these results with a fresh benchmark or a complete timed reader.
