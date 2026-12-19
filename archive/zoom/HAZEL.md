# Can a model point to a complete quotation by beginning to copy it?

[Shortcomings of the earlier evidence reader](evidence/CAMELLIA.md) · [Earlier question likelihood](evidence/MAGNOLIA.md) · [Exact task](GUTEN.md) · [Decision criteria](GOALS-UPDATE.md)

## Why try this?

The earlier book reader often showed no word at any possible supporting location. Asking a model how likely a given question is from each passage helped, but this left the location inside each passage uncertain. Invert the direction. Show one question and the unmarked passages together. Ask a generative model to quote the words needed for the answer. Measure how it moves among **physically present alternatives**, as opposed to interpreting a plausible string as a citation.

[Autoregressive search](https://arxiv.org/abs/2204.10628) uses generated substrings for retrieval. [Constrained hybrid decoding](https://arxiv.org/abs/2609.10046) studies literal span generation in a speculative system. [Literary evidence retrieval](https://aclanthology.org/2025.acl-short.29/) uses a missing quotation in criticism as the cue. Here each query is a fixed question on a single book, with no missing-quote template. The three tasks have different evaluation rules. This experiment extends the local [GutenQA](https://aclanthology.org/2024.findings-emnlp.377/) evidence task. It does not import an external accuracy.

## Input and output

Keep all 100 books in their original split of 24 fitting, 16 development and 60 previously inspected evaluation books. The final denominator is 1,800 requests, including absent references. Keep the 32 earlier proposed regions and their measurements available to the direct readers. Use the same eight source neighborhoods as MAGNOLIA for an extra reading. Merge only overlapping or touching ranges within the same stored passage. Keep every absolute word address once, earlier proposal rank first. Insert explicit gaps between disjoint pieces. Supply no other question, answer, book title, label, reference, or generated text. Check the original Unicode, punctuation, offsets and token boundaries. Never expose the training answer when building a prompt. Charge every new operation in a future service comparison.

Use the local four-bit Qwen3 4B reader fixed in DAISY. End the instruction with a request for one continuous verbatim span. Prefill the answer header. The next tokens can begin a quote at any whitespace word in the visible material. A prefix is a sequence of ordinary model token IDs, independent of the labels. Build a tree in which two starts share a node if their possible copies begin identically. Compare one-token evidence with deeper branch resolution. Use a distinct terminator for the end of a candidate excerpt. A start can remain ambiguous at the finest sampled resolution. Preserve all corresponding addresses and compare uniform and informative allocation. Constrain output by reconstructing the words from the source. Never decode an unsupported word and treat it as original.

## Two forms of uncertainty

1. **Start.** At a split measure the logits of all feasible next tokens. Compare the direct token probabilities, direct greedy copying, conditional normalization among legal children, and correction for concentration on ambiguous branches. Constrain final quotation mass to be nonnegative and respect each branch's descendants. A repeated prefix does not on its own establish a repeated fact.
2. **End.** For selected opening words, extend the exact source copy. Observe the preference for stopping versus copying the next token, and also the model's actual probability of each. Retain the identity of the next word. A normalized endpoint hazard gives a survival equation with total stop probability at most one. Truncation leaves a censored tail. Never infer that a forced endpoint is known to be the end of a true quotation.

Freeze the actual measurement and controls after a training-only pilot. Require literal input reconstruction and an independent causal reference. Check for dependence on unrelated continuations, disagreement at branches, cost and stability before the full measurement. Do not equate any recovered next-token preference with human correctness.

## Decision

Train and select only on the designated books. Compare matched direct readers with all raw logits, location features, scores and conventional training, including independent displays. Give every baseline the same new opportunities. Require 48, 112 and 224 word displays, exact nested position checks and intact cue-bearing sentences, plus a separate strict sentence audit. Preserve earlier strong comparisons including the new purpose-built quotation policies. Retain the original answer and meaning tests separately. Seal the decision plan before evaluation. Reselect best controls inside at least 10,000 paired whole-book draws, checking each level, the mean and simultaneous lower limits. This is exploratory. Growth in evidence exposure, literal quotation fidelity and answering correctly are separate outcomes.
