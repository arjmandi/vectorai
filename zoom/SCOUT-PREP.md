# Can the new observations be reconstructed before paying for an answer?

Use the [learned word model](evidence/GATHER.md) on the existing three 10,000-request panels. For these panels the earlier recording retained the first locator, addresses, raw text tokens and all full replies. It did not retain the 384-dimensional token features used to train the new projection. Reconstruct the frozen ninth layer of the same BGE encoder on CPU from the original token streams. Use a single calculation per document and a new one per question. Read the stored opening features and candidate IDs only. Do not read the paid observations, correct addresses or grades during this step.

Check the same routine against saved ninth-layer outputs on a small training sample before applying it to the three panels. Preserve original questions, candidate sets, first locator votes, prices and reference scores. Exclude these CPU preparation times from any claim about live latency. Their purpose is to isolate the effect of new observations when every reader sees the same actual verifier outputs. A future timed experiment must regenerate the observations within the live service and count all costs.

Store the private features in a separate directory and record content digests. Nothing about the new full-reader decisions or gains is to be measured until the policy and grading rules are fixed.
