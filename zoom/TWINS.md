# Can we replace both sides of the reader?

**15 December 2026.** A compact book is only part of the cost. In a development timing on three books, converting one question to 32 directions usually cost more than scoring even a few hundred selected passages. Creating the original full passage vectors before compression also takes a substantial time. These observations came from a busy system. They identify work to remove and cannot establish a speed ratio.

The [earlier writer](VERTICES-MENU.md) reads every new book with a 12-layer transformer. Its new questions use that same model. Here we will try to learn how both objects move in the scoring function. At deployment neither side of the fully replaced system may use the teacher. Also test each substitution alone. A reduction in writing work is especially important when a reader will search only one book a few times.

## What should transfer?

At one query position let $u,v$ be a candidate question vector and a candidate passage vector. Let $a,b$ be their deviations from our current estimate to the teacher. During a simultaneous linear change of both sides, the score along this edge at time $t$ is

$$
(u+t a)^\top(v+t b)=u^\top v+t(a^\top v+u^\top b)+t^2a^\top b.
$$

The passage response is the upper envelope over its available edges. The right derivative on a tie is the largest current derivative among the tied edges. Integrating the winning derivative recovers the difference of responses. Reducing the error in a vector uniformly in all directions can be inefficient. Many directions are never requested. Even a small error can matter when a direction is frequently exposed or when two different passages receive similar scores. We want to transfer the **operation**. To distinguish that goal from simple distillation, retain matched ordinary representation and score baselines.

The same word means different things in different sentences. A fixed per-token table is the first control. Estimate a context-dependent correction using a much smaller shared network with the ordered words, visible expansion markers and positions. Compare with real attention, the existing direct controls and independent scoring of fixed numbers of candidates. A gradient-based method that loses to a simpler trained system will be reported as such.

## Material permitted for learning

Use only the 16 training editions from the book comparison for novel-specific supervision, including the 1,643 training questions. Reuse the projected vectors and aligned token IDs of these books. Use questions from the [SQuAD 1.1 training file](https://rajpurkar.github.io/SQuAD-explorer/) without answer labels. Create single- and two-question strings to cover short and long inputs. Also expose rare WordPiece types in artificial positions of the training questions and training paragraphs. Their targets are just responses of the same frozen pretrained model to the specified token arrays. Such probes are **not** answerable test questions. Their sole purpose is to cover vocabulary and position effects. All arrays, source passages and weights stay local.

The question training bank will include 16,384 single questions, 16,384 pairs, 32,768 training-book questions with token substitutions and 1,643 unaltered training-book questions. A separate set of 8,192 fixed-length artificial passages will provide lexical anchors for the document side. Verify the prompt IDs, positional expansion, attention mask and normalization against the public encoder before accepting any new targets. Check all input and output shapes, hashes, norms and the training-only restriction. Preserve untouched validation and test banks for system evaluation. No answer label may affect this numerical transfer.

A second contract will specify full training and comparisons after the training diagnostics. Retain the criteria from [the book comparison](VERTICES.md). Count training, preprocessing, full memory including dictionaries and model, timing for a fresh question, and any extra teacher evaluations. Report projected break-even separately from measured service costs. The reader will still need the text for quotations. The 20 test editions remain a familiar collection.

## Related designs to distinguish

[Fast asymmetric query encoding](https://aclanthology.org/2024.findings-naacl.4/) uses a smaller query encoder with a larger passage model. [ColBERTer](https://arxiv.org/abs/2203.13088) learns to compress and combine representations, including unique words. [SPLATE](https://arxiv.org/abs/2404.13950) learns sparse candidates from the original frozen model. [LEMUR](https://arxiv.org/abs/2601.21853) learns a reduction from multi-vector search to a single-vector index. [Constant-space representations](https://arxiv.org/abs/2504.01818) fix the number of document vectors. These are relevant alternatives. A comparison with our own direct baseline alone cannot establish superiority over any released system.
